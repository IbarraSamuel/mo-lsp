"""Unit tests for `mo_v4.base`."""

from std.atomic import Atomic, Ordering
from std.collections import Dict, List, Optional
from std.memory import MutPointer, Pointer
from std.sys import inlined_assembly

from _harness import (
    TestRunner,
    assert_equal,
    assert_false,
    assert_not_equal,
    assert_raises,
    assert_true,
)
from mo_v4.base import (
    AnalysisResult,
    AnalysisStatus,
    BodyId,
    BumpArena,
    CancelToken,
    DeclId,
    DeclKey,
    DiagId,
    DiagNote,
    Diagnostic,
    DiagnosticEngine,
    ExprId,
    FileId,
    FileLineIndex,
    FrozenArc,
    INTERNER_LOCAL_MASK,
    INTERNER_SHARDS,
    IndeterminateReason,
    LspPosition,
    LspRange,
    ModuleId,
    NodeId,
    OriginId,
    PersistentMap,
    PersistentVec,
    ScopeId,
    Severity,
    ShardedDeclInterner,
    ShardedSymInterner,
    StringInterner,
    SymId,
    TextSpan,
    TraitId,
    TypeId,
    escape_json_string,
    fnv1a_64,
    fnv1a_64_str,
    fnv1a_64_u32,
    fnv1a_64_u64,
    hash128,
    hash128_str,
)
from perno import (
    ComputePool,
    FiberIo,
    IoGroup,
    StopSource,
    oneshot_channel,
    sim_run,
)
from perno.spi import (
    NoopProactor,
    OneshotSender,
    SimFaultConfig,
    SimProactor,
    WorkerHandle,
    compute_pool_config,
)


@inline(.always)
def _keep_alive[T: AnyType](p: MutPointer[T, MutUnsafeUntrackedOrigin]):
    inlined_assembly[
        "", NoneType, constraints="r,~{memory}", has_side_effect=True
    ](p.unsafe_bitcast[NoneType]())


def test_ids_and_decl_key() raises:
    assert_false(FileId.INVALID.is_valid())
    assert_false(SymId.INVALID.is_valid())
    assert_false(DeclId.INVALID.is_valid())
    assert_false(TypeId.INVALID.is_valid())
    assert_false(TraitId.INVALID.is_valid())
    assert_false(OriginId.INVALID.is_valid())
    assert_false(NodeId.INVALID.is_valid())
    assert_false(DiagId.INVALID.is_valid())
    assert_false(ModuleId.INVALID.is_valid())
    assert_false(ScopeId.INVALID.is_valid())
    assert_false(BodyId.INVALID.is_valid())
    assert_false(ExprId.INVALID.is_valid())

    assert_equal(FileId.INVALID.raw, UInt32.max)
    assert_true(FileId(0).is_valid())
    assert_true(SymId(42).is_valid())
    assert_true(DeclId(1).is_valid())
    assert_true(TypeId(2).is_valid())
    assert_true(TraitId(3).is_valid())
    assert_true(OriginId(4).is_valid())
    assert_true(NodeId(5).is_valid())
    assert_true(DiagId(6).is_valid())
    assert_true(ModuleId(7).is_valid())
    assert_true(ScopeId(8).is_valid())
    assert_true(BodyId(9).is_valid())
    assert_true(ExprId(10).is_valid())

    var p1 = List[SymId]()
    p1.append(SymId(10))
    p1.append(SymId(20))
    var p2 = List[SymId]()
    p2.append(SymId(10))
    p2.append(SymId(20))
    var p3 = List[SymId]()
    p3.append(SymId(10))
    p3.append(SymId(21))

    var k1 = DeclKey(FileId(1), p1, UInt32(0))
    var k2 = DeclKey(FileId(1), p2, UInt32(0))
    var k3 = DeclKey(FileId(1), p1, UInt32(1))
    var k4 = DeclKey(FileId(2), p1, UInt32(0))
    var k5 = DeclKey(FileId(1), p3, UInt32(0))

    assert_equal(k1, k2)
    assert_equal(k1.stable_hash64(), k2.stable_hash64())
    assert_not_equal(k1, k3)
    assert_not_equal(k1, k4)
    assert_not_equal(k1, k5)

    var m = Dict[DeclKey, DeclId]()
    m[k1.copy()] = DeclId(99)
    var found = m.find(k2)
    assert_true(Bool(found))
    assert_equal(found.value(), DeclId(99))
    assert_false(Bool(m.find(k3)))


def test_hashing() raises:
    # Official FNV-1a 64-bit test vectors.
    assert_equal(fnv1a_64_str(""), UInt64(0xCBF2_9CE4_8422_2325))
    assert_equal(fnv1a_64_str("a"), UInt64(0xAF63_DC4C_8601_EC8C))
    assert_equal(fnv1a_64_str("foobar"), UInt64(0x8594_4171_F739_67E8))

    var s1 = String("hello mojo v4 deterministic hash")
    var s2 = String("hello mojo v4 deterministic hasi")
    assert_equal(fnv1a_64(s1.as_bytes()), fnv1a_64_str(s1))
    assert_not_equal(fnv1a_64_str(s1), fnv1a_64_str(s2))

    var h128_a = hash128_str(s1)
    var h128_b = hash128_str(s1)
    var h128_c = hash128_str(s2)
    assert_equal(h128_a[0], h128_b[0])
    assert_equal(h128_a[1], h128_b[1])
    assert_not_equal(h128_a[0], h128_c[0])
    assert_not_equal(h128_a[1], h128_c[1])

    # Exercise short (<8), medium (8..15), and multi-stripe (>32) inputs.
    assert_not_equal(hash128_str("")[0], hash128_str("x")[0])
    assert_not_equal(hash128_str("12345678")[0], hash128_str("12345679")[0])
    assert_not_equal(
        hash128_str("1234567890abcdef")[1],
        hash128_str("1234567890abcdeg")[1],
    )
    assert_not_equal(
        fnv1a_64_u32(UInt64(1), UInt32(7)),
        fnv1a_64_u32(UInt64(1), UInt32(8)),
    )
    assert_not_equal(
        fnv1a_64_u64(UInt64(1), UInt64(0x1000_0000_0000_0001)),
        fnv1a_64_u64(UInt64(1), UInt64(0x1000_0000_0000_0002)),
    )


struct _SnapPayload(Deinitable, Movable):
    var version: UInt64
    var checksum: UInt64

    def __init__(out self, version: UInt64, checksum: UInt64):
        self.version = version
        self.checksum = checksum


def test_frozen_arc() raises:
    var orig = FrozenArc[_SnapPayload](_SnapPayload(UInt64(3), UInt64(0xBEEF)))
    assert_equal(orig.strong_count(), UInt64(1))
    assert_equal(orig.get().version, UInt64(3))
    assert_equal(orig.get().checksum, UInt64(0xBEEF))

    var clone = orig
    assert_true(clone is orig)
    assert_equal(orig.strong_count(), UInt64(2))
    assert_equal(clone.get().version, UInt64(3))

    # Verify direct Send/Sync transfer through perno OneshotChannel.
    var got_ver = UInt64(0)
    var got_same = False
    var orig_copy = orig
    var gv_ptr = Pointer(to=got_ver).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var gs_ptr = Pointer(to=got_same).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var oc_ptr = Pointer(to=orig_copy).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()

    def _channel_test(
        mut io: FiberIo[SimProactor],
    ) raises {imm gv_ptr, imm gs_ptr, imm oc_ptr} -> Bool:
        var tx, rx = oneshot_channel[FrozenArc[_SnapPayload]]()
        tx^.send(oc_ptr[])
        var received = io.async_op(rx^)
        gv_ptr[] = received.get().version
        gs_ptr[] = received is oc_ptr[]
        return gs_ptr[] and gv_ptr[] == UInt64(3)

    var sim = sim_run(
        UInt64(0xB45E_0001),
        SimFaultConfig(),
        _channel_test,
    )
    assert_true(sim.value)
    assert_true(sim.zero_leaks)
    assert_equal(sim.open_fds, 0)
    _keep_alive(gv_ptr)
    _keep_alive(gs_ptr)
    _keep_alive(oc_ptr)
    assert_equal(got_ver, UInt64(3))
    assert_true(got_same)
    assert_equal(orig_copy.strong_count(), UInt64(2))
    assert_equal(orig.get().checksum, UInt64(0xBEEF))

    # Concurrent read across 4 ComputePool threads.
    var ok_count = Atomic[Int](0)
    var ok_ptr = Pointer(to=ok_count).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var arc_ptr = Pointer(to=orig).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    with ComputePool(compute_pool_config(num_threads=4)) as pool:

        def _read_chunk(lo: Int, hi: Int) {imm ok_ptr, imm arc_ptr}:
            var local = arc_ptr[]
            for _ in range(lo, hi):
                if local.get().version == UInt64(
                    3
                ) and local.get().checksum == UInt64(0xBEEF):
                    _ = ok_ptr[].fetch_add[ordering=Ordering.relaxed](1)

        pool[].parallel_for_chunks(0, 128, 8, _read_chunk)
    _keep_alive(ok_ptr)
    _keep_alive(arc_ptr)
    assert_equal(orig.strong_count(), UInt64(1))
    assert_equal(orig.get().version, UInt64(3))
    assert_equal(ok_count.load[ordering=Ordering.acquire](), 128)


def test_cancel_token_and_stop_source() raises:
    var none_tok = CancelToken.none()
    assert_false(none_tok.enabled)
    assert_false(none_tok.is_cancelled())
    none_tok.cancel()
    assert_false(none_tok.is_cancelled())
    assert_equal(none_tok.bump_rev(), UInt64(0))

    var tok = CancelToken.new(UInt64(10))
    var child = tok.child_for_request()
    assert_true(tok.enabled)
    assert_false(tok.is_cancelled())
    assert_false(child.is_cancelled())
    assert_equal(child.current_rev(), UInt64(10))

    # Explicit request cancel hits only the child token, not parent rev.
    child.cancel()
    assert_true(child.is_cancelled())
    assert_true(child.is_request_cancelled())
    assert_false(tok.is_cancelled())

    # Workspace revision bump invalidates stale sibling tokens.
    var child2 = tok.child_for_request()
    assert_false(child2.is_cancelled())
    var next_rev = tok.bump_rev()
    assert_equal(next_rev, UInt64(11))
    assert_true(tok.is_cancelled())
    assert_true(child2.is_cancelled())

    # Bridge with perno StopSource / StopToken.
    var stop_src = StopSource()
    var bridged = CancelToken.from_stop_token(stop_src.token())
    var bridged_child = bridged.child_for_request()
    assert_true(bridged.enabled)
    assert_false(bridged.is_cancelled())
    assert_false(bridged_child.is_cancelled())
    assert_true(bridged.stop_token().stop_possible())

    var worker = WorkerHandle.standalone()
    var fired = stop_src.request_stop(worker)
    assert_true(fired)
    assert_true(bridged.is_cancelled())
    assert_true(bridged.is_request_cancelled())
    assert_true(bridged_child.is_cancelled())


def test_string_interner() raises:
    var si = StringInterner()
    assert_equal(len(si), 0)
    var a1 = si.intern("alpha")
    var b1 = si.intern("beta")
    var a2 = si.intern("alpha")
    assert_equal(a1, a2)
    assert_not_equal(a1, b1)
    assert_equal(len(si), 2)
    assert_equal(si.resolve(a1), "alpha")
    assert_equal(si.resolve(b1), "beta")
    assert_true(Bool(si.lookup("alpha")))
    assert_false(Bool(si.lookup("gamma")))
    assert_equal(si.resolve(SymId.INVALID), "")
    assert_false(Bool(si.resolve_opt(SymId(999))))


def test_sharded_sym_interner_mt() raises:
    var interner = ShardedSymInterner()
    var ip = Pointer(to=interner).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()

    comptime N_KEYS = 256
    comptime TOTAL_OPS = 8000
    var keys = List[String](capacity=N_KEYS)
    for i in range(N_KEYS):
        keys.append(String(t"mo_v4_sym_{i}"))
    var kp = Pointer(to=keys).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()

    var ids = List[SymId](length=TOTAL_OPS, fill=SymId.INVALID)
    var idp = Pointer(to=ids).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()

    with ComputePool(compute_pool_config(num_threads=4)) as pool:

        def _worker(lo: Int, hi: Int) {imm ip, imm kp, imm idp}:
            for idx in range(lo, hi):
                var k = idx % N_KEYS
                idp[][idx] = ip[].intern(kp[][k])

        pool[].parallel_for_chunks(0, TOTAL_OPS, 125, _worker)

    _keep_alive(ip)
    _keep_alive(kp)
    _keep_alive(idp)
    assert_equal(interner.total_count(), N_KEYS)

    for k in range(N_KEYS):
        var first = ids[k]
        assert_true(first.is_valid())
        var shard_id = Int(first.raw >> UInt32(24))
        assert_true(shard_id >= 0 and shard_id < INTERNER_SHARDS)
        assert_true(Int(first.raw & INTERNER_LOCAL_MASK) < N_KEYS)
        assert_equal(interner.resolve(first), keys[k])
        var looked = interner.lookup(keys[k])
        assert_true(Bool(looked))
        assert_equal(looked.value(), first)
        var j = k + N_KEYS
        while j < TOTAL_OPS:
            assert_equal(ids[j], first)
            j += N_KEYS

    assert_equal(interner.resolve(SymId.INVALID), "")
    assert_false(Bool(interner.resolve_opt(SymId(UInt32(20) << UInt32(24)))))


def test_sharded_decl_interner_mt() raises:
    var interner = ShardedDeclInterner()
    var ip = Pointer(to=interner).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()

    comptime N_KEYS = 128
    comptime TOTAL_OPS = 4096
    var keys = List[DeclKey](capacity=N_KEYS)
    for i in range(N_KEYS):
        var path = List[SymId]()
        path.append(SymId(UInt32(i)))
        path.append(SymId(UInt32(i * 3 + 1)))
        keys.append(DeclKey(FileId(UInt32(i % 7)), path, UInt32(i % 3)))
    var kp = Pointer(to=keys).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()

    var ids = List[DeclId](length=TOTAL_OPS, fill=DeclId.INVALID)
    var idp = Pointer(to=ids).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()

    with ComputePool(compute_pool_config(num_threads=4)) as pool:

        def _worker(lo: Int, hi: Int) {imm ip, imm kp, imm idp}:
            for idx in range(lo, hi):
                var k = idx % N_KEYS
                idp[][idx] = ip[].intern(kp[][k])

        pool[].parallel_for_chunks(0, TOTAL_OPS, 128, _worker)

    _keep_alive(ip)
    _keep_alive(kp)
    _keep_alive(idp)
    assert_equal(interner.total_count(), N_KEYS)

    for k in range(N_KEYS):
        var first = ids[k]
        assert_true(first.is_valid())
        var resolved = interner.resolve(first)
        assert_true(Bool(resolved))
        assert_equal(resolved.value(), keys[k])
        var looked = interner.lookup(keys[k])
        assert_true(Bool(looked))
        assert_equal(looked.value(), first)
        var j = k + N_KEYS
        while j < TOTAL_OPS:
            assert_equal(ids[j], first)
            j += N_KEYS

    assert_false(Bool(interner.resolve(DeclId.INVALID)))


def test_analysis_result_and_diag_engine() raises:
    var ok = AnalysisResult[Int].known(42)
    assert_true(ok.is_known())
    assert_false(ok.is_failed())
    assert_false(ok.is_indeterminate())
    assert_equal(ok.status, AnalysisStatus.KNOWN)
    assert_equal(ok.unwrap(), 42)

    var fail = AnalysisResult[Int].failed(DiagId(7))
    assert_true(fail.is_failed())
    assert_equal(fail.diag_id, DiagId(7))
    with assert_raises():
        _ = fail.unwrap()

    var ind = AnalysisResult[Int].indeterminate(
        IndeterminateReason.FUEL_EXHAUSTED
    )
    assert_true(ind.is_indeterminate())
    assert_equal(ind.reason, IndeterminateReason.FUEL_EXHAUSTED)
    assert_equal(String(ind.reason.as_str()), "fuel_exhausted")
    with assert_raises():
        _ = ind.unwrap()

    var eng = DiagnosticEngine()
    var span_b = TextSpan(
        "b.mojo", UInt32(10), UInt32(15), UInt32(3), UInt32(2)
    )
    var span_a = TextSpan("a.mojo", UInt32(0), UInt32(4), UInt32(1), UInt32(1))

    # Indeterminate-dependent error MUST be dropped.
    var dropped = eng.emit_error(
        "cascade-err",
        "bad downstream type",
        span_a,
        depends_on_indeterminate=True,
    )
    assert_false(dropped.is_valid())
    assert_equal(eng.suppressed_count, 1)

    # Also test direct push to records gets filtered on read/render.
    eng.records.append(
        Diagnostic(
            DiagId(500),
            Severity.ERROR,
            "cascade-direct",
            "should never appear",
            span_a,
            List[DiagNote](),
            True,
        )
    )

    # Emit out-of-order + duplicate diagnostics.
    var notes = List[DiagNote]()
    notes.append(DiagNote('see "decl"\nline2', span_b))
    _ = eng.emit_warning("unused-var", "unused `x`", span_b)
    _ = eng.emit_error(
        "type-mismatch",
        "expected Int, got String",
        span_a,
        notes,
        False,
        Optional(String("custom else")),
    )
    # Duplicate of the error above (must be deduped).
    _ = eng.emit_error("type-mismatch", "expected Int, got String", span_a)
    _ = eng.emit_note("info-note", "context note", span_a)

    var counts = eng.counts()
    assert_equal(counts[0], 1)
    assert_equal(counts[1], 1)
    assert_true(eng.has_errors())

    var ordered = eng.ordered_deduplicated()
    assert_equal(len(ordered), 3)
    assert_equal(ordered[0].severity, Severity.ERROR)
    assert_equal(ordered[0].span.file_path, "a.mojo")
    assert_equal(ordered[1].severity, Severity.NOTE)
    assert_equal(ordered[1].span.file_path, "a.mojo")
    assert_equal(ordered[2].severity, Severity.WARNING)
    assert_equal(ordered[2].span.file_path, "b.mojo")

    var human = eng.render_human()
    assert_true(
        "a.mojo:1:1: error [type-mismatch]: expected Int, got String" in human
    )
    assert_true("(else: custom else)" in human)
    assert_true("b.mojo:3:2: warning [unused-var]: unused `x`" in human)
    assert_true("1 error(s), 1 warning(s)" in human)
    assert_false("cascade-err" in human)
    assert_false("cascade-direct" in human)

    var json = eng.render_json_v1(1)
    assert_true(
        json.startswith(
            '{"schema_version":1,"tool":"mo-check","exit_code":1,"summary":{"errors":1,"warnings":1},"diagnostics":['
        )
    )
    assert_true('"code":"type-mismatch"' in json)
    assert_true('"custom_else_message":"custom else"' in json)
    assert_true('"custom_else_message":null' in json)
    assert_true(
        '"span":{"file":"a.mojo","start_byte":0,"end_byte":4,"line":1,"col":1}'
        in json
    )
    assert_true('see \\"decl\\"\\nline2' in json)
    assert_false("cascade-err" in json)
    assert_false("cascade-direct" in json)

    assert_equal(escape_json_string('a\tb\rc\n"\\'), 'a\\tb\\rc\\n\\"\\\\')


def test_file_line_index_utf16() raises:
    # Line 0: ASCII + CRLF ("ab\r\n" -> bytes 0..4)
    # Line 1: 2-byte BMP "é" (U+00E9, 2B, 1 UTF-16) + 3-byte BMP "中" (U+4E2D, 3B, 1 UTF-16) + "\n"
    #         bytes: 4..6 ("é"), 6..9 ("中"), 9 ("\n")
    # Line 2: 4-byte non-BMP "😀" (U+1F600, 4B, 2 UTF-16) + "z" (1B, 1 UTF-16)
    #         bytes: 10..14 ("😀"), 14 ("z"), total = 15
    var src = String("ab\r\né中\n😀z")
    var idx = FileLineIndex(src)
    assert_equal(idx.line_count(), 3)
    assert_equal(idx.line_text(src, 1), "ab")
    assert_equal(idx.line_text(src, 2), "é中")
    assert_equal(idx.line_text(src, 3), "😀z")

    assert_equal(idx.line_col(UInt32(0)), (UInt32(1), UInt32(1)))
    assert_equal(idx.line_col(UInt32(4)), (UInt32(2), UInt32(1)))
    assert_equal(idx.line_col_0based(UInt32(4)), (UInt32(1), UInt32(0)))

    # UTF-16 positions on BMP line.
    assert_equal(idx.utf16_pos(src, UInt32(4)), LspPosition(1, 0))
    assert_equal(idx.utf16_pos(src, UInt32(6)), LspPosition(1, 1))
    assert_equal(idx.utf16_pos(src, UInt32(9)), LspPosition(1, 2))

    # UTF-16 positions on non-BMP emoji line (surrogate pair = 2 UTF-16 units).
    assert_equal(idx.utf16_pos(src, UInt32(10)), LspPosition(2, 0))
    assert_equal(idx.utf16_pos(src, UInt32(14)), LspPosition(2, 2))
    assert_equal(idx.utf16_pos(src, UInt32(15)), LspPosition(2, 3))

    var rng = idx.utf16_range(src, UInt32(10), UInt32(15))
    assert_equal(rng, LspRange(LspPosition(2, 0), LspPosition(2, 3)))

    # Round-trip UTF-16 -> byte offset, including mid-surrogate snap & clamps.
    assert_equal(idx.byte_offset_from_utf16(src, LspPosition(1, 1)), UInt32(6))
    assert_equal(idx.byte_offset_from_utf16(src, LspPosition(1, 2)), UInt32(9))
    assert_equal(idx.byte_offset_from_utf16(src, LspPosition(2, 0)), UInt32(10))
    # Mid-surrogate col=1 snaps back to start of emoji (byte 10).
    assert_equal(idx.byte_offset_from_utf16(src, LspPosition(2, 1)), UInt32(10))
    assert_equal(idx.byte_offset_from_utf16(src, LspPosition(2, 2)), UInt32(14))
    assert_equal(idx.byte_offset_from_utf16(src, LspPosition(2, 3)), UInt32(15))
    # Past EOL clamps before CRLF on line 0 (byte 2).
    assert_equal(idx.byte_offset_from_utf16(src, LspPosition(0, 99)), UInt32(2))
    # Past EOF clamps to source len (byte 15).
    assert_equal(
        idx.byte_offset_from_utf16(src, LspPosition(99, 5)), UInt32(15)
    )


def test_persistent_map_and_vec() raises:
    # PersistentMap: insert, overwrite, speculative fork, remove, structural sharing.
    var m0 = PersistentMap[Int, Int]()
    assert_true(m0.is_empty())
    assert_equal(len(m0), 0)

    var m1 = m0
    for i in range(200):
        m1 = m1.insert(i, i * 10)
    assert_equal(len(m0), 0)
    assert_equal(len(m1), 200)

    # Fork identical snapshot in O(1).
    var m_fork = m1
    assert_true(m_fork.shares_root(m1))
    var m2 = m_fork.insert(42, 9999).insert(500, 1234).remove(17)
    assert_false(m2.shares_root(m1))

    # Original snapshot completely untouched (zero undo log).
    assert_equal(len(m1), 200)
    assert_equal(m1.get(42).value(), 420)
    assert_false(m1.contains(500))
    assert_equal(m1.get(17).value(), 170)

    # Speculative branch has all modifications.
    assert_equal(len(m2), 200)
    assert_equal(m2.get(42).value(), 9999)
    assert_equal(m2.get(500).value(), 1234)
    assert_false(m2.contains(17))
    assert_equal(m2.get(0).value(), 0)
    assert_equal(m2.get(199).value(), 1990)

    var m_items = m1.items()
    assert_equal(len(m_items), 200)

    # Remove absent key returns clone sharing root.
    var m_noop = m1.remove(999999)
    assert_true(m_noop.shares_root(m1))

    # PersistentVec across 32, 33, 1024, 1057 trie height boundaries.
    var v0 = PersistentVec[Int]()
    assert_true(v0.is_empty())
    var v = v0
    comptime V_COUNT = 1100
    for i in range(V_COUNT):
        v = v.push(i)
    assert_equal(len(v0), 0)
    assert_equal(len(v), V_COUNT)
    for i in range(V_COUNT):
        assert_equal(v.get(i).value(), i)
    assert_false(Bool(v.get(-1)))
    assert_false(Bool(v.get(V_COUNT)))

    # Set inside trie preserves tail sharing; set inside tail preserves root sharing.
    var v_mod_trie = v.set(10, 7777)
    assert_true(v_mod_trie.shares_tail(v))
    assert_false(v_mod_trie.shares_root(v))
    assert_equal(v.get(10).value(), 10)
    assert_equal(v_mod_trie.get(10).value(), 7777)

    var v_mod_tail = v.set(V_COUNT - 1, 8888)
    assert_true(v_mod_tail.shares_root(v))
    assert_false(v_mod_tail.shares_tail(v))
    assert_equal(v.get(V_COUNT - 1).value(), V_COUNT - 1)
    assert_equal(v_mod_tail.get(V_COUNT - 1).value(), 8888)

    with assert_raises():
        _ = v.set(V_COUNT, 0)

    # Pop all elements back down to empty, verifying prefix integrity across boundaries.
    var vp = v
    for remaining in range(V_COUNT, 0, -1):
        assert_equal(len(vp), remaining)
        assert_equal(vp.get(remaining - 1).value(), remaining - 1)
        vp = vp.pop()
    assert_true(vp.is_empty())
    assert_equal(len(v), V_COUNT)


def test_bump_arena() raises:
    var arena = BumpArena(chunk_size=128)
    assert_equal(arena.chunk_count(), 0)
    assert_equal(arena.bytes_used(), 0)

    var p1 = arena.alloc_bytes(7, align=1)
    p1[unsafe_offset=0] = UInt8(0xAB)
    var p8 = arena.alloc_bytes(16, align=8)
    assert_equal(Int(p8) & 7, 0)
    var p64 = arena.alloc_bytes_zeroed(32, align=64)
    assert_equal(Int(p64) & 63, 0)
    for i in range(32):
        assert_equal(p64[unsafe_offset=i], UInt8(0))

    # Oversized allocation triggers a dedicated chunk without corrupting earlier data.
    var big = arena.alloc_bytes(512, align=16)
    assert_equal(Int(big) & 15, 0)
    big[unsafe_offset=0] = UInt8(0x11)
    big[unsafe_offset=511] = UInt8(0x22)
    assert_equal(p1[unsafe_offset=0], UInt8(0xAB))
    assert_true(arena.chunk_count() >= 2)

    var copied = arena.alloc_str("hello arena!")
    assert_equal(String(copied), "hello arena!")

    var used_before = arena.bytes_used()
    assert_true(used_before >= 512 + 32 + 16 + 7)

    arena.reset()
    assert_equal(arena.chunk_count(), 1)
    assert_equal(arena.bytes_used(), 0)
    var after = arena.alloc_str("reused")
    assert_equal(String(after), "reused")
    assert_equal(arena.bytes_used(), 6)


def test_try_byte_offset_from_utf16() raises:
    # Line 0: "ab\r\n" (bytes 0..4, content len 2)
    # Line 1: "é中\n" (bytes 4..10, 2 UTF-16 code units)
    # Line 2: "😀z" (bytes 10..15, 3 UTF-16 code units)
    var src = String("ab\r\né中\n😀z")
    var idx = FileLineIndex(src)

    # Valid positions & trailing-edge columns (`col == line_len`).
    assert_equal(
        idx.try_byte_offset_from_utf16(src, LspPosition(0, 0)).value(),
        UInt32(0),
    )
    assert_equal(
        idx.try_byte_offset_from_utf16(src, LspPosition(0, 2)).value(),
        UInt32(2),
    )
    assert_false(Bool(idx.try_byte_offset_from_utf16(src, LspPosition(0, 3))))
    assert_equal(
        idx.try_byte_offset_from_utf16(src, LspPosition(1, 1)).value(),
        UInt32(6),
    )
    assert_equal(
        idx.try_byte_offset_from_utf16(src, LspPosition(1, 2)).value(),
        UInt32(9),
    )
    assert_false(Bool(idx.try_byte_offset_from_utf16(src, LspPosition(1, 3))))
    # Mid-surrogate col=1 snaps back to start of emoji (byte 10).
    assert_equal(
        idx.try_byte_offset_from_utf16(src, LspPosition(2, 1)).value(),
        UInt32(10),
    )
    assert_equal(
        idx.try_byte_offset_from_utf16(src, LspPosition(2, 2)).value(),
        UInt32(14),
    )
    assert_equal(
        idx.try_byte_offset_from_utf16(src, LspPosition(2, 3)).value(),
        UInt32(15),
    )
    assert_false(Bool(idx.try_byte_offset_from_utf16(src, LspPosition(2, 4))))
    assert_false(Bool(idx.try_byte_offset_from_utf16(src, LspPosition(3, 0))))

    # Empty trailing line after final '\n'.
    var trailing = String("a\n")
    var tidx = FileLineIndex(trailing)
    assert_equal(
        tidx.try_byte_offset_from_utf16(trailing, LspPosition(0, 1)).value(),
        UInt32(1),
    )
    assert_false(
        Bool(tidx.try_byte_offset_from_utf16(trailing, LspPosition(0, 2)))
    )
    assert_equal(
        tidx.try_byte_offset_from_utf16(trailing, LspPosition(1, 0)).value(),
        UInt32(2),
    )
    assert_false(
        Bool(tidx.try_byte_offset_from_utf16(trailing, LspPosition(1, 1)))
    )
    assert_false(
        Bool(tidx.try_byte_offset_from_utf16(trailing, LspPosition(2, 0)))
    )

    # Empty document (`n_lines == 1`, `source_len == 0`).
    var empty_src = String("")
    var eidx = FileLineIndex(empty_src)
    assert_equal(
        eidx.try_byte_offset_from_utf16(empty_src, LspPosition(0, 0)).value(),
        UInt32(0),
    )
    assert_false(
        Bool(eidx.try_byte_offset_from_utf16(empty_src, LspPosition(0, 1)))
    )
    assert_false(
        Bool(eidx.try_byte_offset_from_utf16(empty_src, LspPosition(1, 0)))
    )

    # Degenerate `n_lines == 0` guard.
    var zidx = FileLineIndex(empty_src)
    zidx.line_starts.clear()
    assert_equal(
        zidx.try_byte_offset_from_utf16(empty_src, LspPosition(0, 0)).value(),
        UInt32(0),
    )
    assert_false(
        Bool(zidx.try_byte_offset_from_utf16(empty_src, LspPosition(0, 1)))
    )
    assert_false(
        Bool(zidx.try_byte_offset_from_utf16(empty_src, LspPosition(1, 0)))
    )

    # Existing clamping API remains unchanged.
    assert_equal(idx.byte_offset_from_utf16(src, LspPosition(0, 99)), UInt32(2))
    assert_equal(
        idx.byte_offset_from_utf16(src, LspPosition(99, 5)), UInt32(15)
    )


def main() raises:
    var runner = TestRunner("mo_v4.base")
    runner.run("ids_and_decl_key", test_ids_and_decl_key)
    runner.run("hashing", test_hashing)
    runner.run("frozen_arc", test_frozen_arc)
    runner.run(
        "cancel_token_and_stop_source", test_cancel_token_and_stop_source
    )
    runner.run("string_interner", test_string_interner)
    runner.run("sharded_sym_interner_mt", test_sharded_sym_interner_mt)
    runner.run("sharded_decl_interner_mt", test_sharded_decl_interner_mt)
    runner.run(
        "analysis_result_and_diag_engine", test_analysis_result_and_diag_engine
    )
    runner.run("file_line_index_utf16", test_file_line_index_utf16)
    runner.run("try_byte_offset_from_utf16", test_try_byte_offset_from_utf16)
    runner.run("persistent_map_and_vec", test_persistent_map_and_vec)
    runner.run("bump_arena", test_bump_arena)
    runner.finish()
