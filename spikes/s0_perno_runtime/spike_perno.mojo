"""S0 Runtime Spike: `perno` v1.3.2 on Mojo 1.3.0 / Linux x86_64.

Validates and benchmarks:
1. Linux proactor probe (`io_uring` vs `epoll` LD-3 gate).
2. `FrozenArc[T]` immutable snapshots shared across `ComputePool` threads and
   passed over `OneshotChannel` via a `Send` wrapper.
3. Sharded append-only concurrent interner (16 cache-line-aligned shards,
   monotonic non-reused IDs) guarded by `SpinLock`, plus `AsyncRwLock`
   read-heavy comparison.
4. In-flight query deduplication inside `FiberExecutor`: concurrent fibers
   requesting the same key park on `OneshotChannel` (`io.async_op(rx^)`) instead
   of duplicating work or blocking an OS thread (`compute_calls == 1`).
5. `ComputePool` (`Runtime[NoopProactor]`) parallel work-stealing,
   `TaskPriority.LATENCY` vs `TaskPriority.BACKGROUND` dispatch (both fallback
   and hybrid P/E pool), and `StopSource` / `StopToken` cancellation.
6. Deterministic `perno.sim_run` (`SimProactor`) debounce coalescing using both
   `TimeoutStopGuard` and `TimingWheel`, plus 50-seed cancellation race stress
   verifying `zero_leaks == True`, `open_fds == 0`, and seed reproducibility.
"""

from std.atomic import Atomic, Ordering
from std.collections import Array, Dict, List, Optional
from std.memory import (
    Allocation,
    Layout,
    MutOpaquePointer,
    OwnedPointer,
    Pointer,
    alloc,
    dealloc,
)
from std.sys import inlined_assembly
from std.testing import assert_equal, assert_false, assert_true

from mo_check.ir.sync import FrozenArc
from perno import (
    AsyncRwLock,
    ComputePool,
    Duration,
    FiberIo,
    IoError,
    IoGroup,
    OneshotChannel,
    Runtime,
    RuntimeConfig,
    StopSource,
    StopToken,
    TaskPriority,
    TimeoutStopGuard,
    oneshot_channel,
    sim_run,
)
from perno.proactor.linux_epoll import (
    LinuxProactorKind,
    probe_linux_proactor_kind,
)
from perno.spi import (
    CalibratedClock,
    ComputeCtx,
    CoreShard,
    FiberExecutor,
    IntrusiveOpHeader,
    NoopProactor,
    OneshotSender,
    OpKind,
    ProactorConfig,
    Send,
    SimFaultConfig,
    SimProactor,
    SleepSender,
    SpinLock,
    Sync,
    TimerNode,
    TimingWheel,
    WithStopToken,
    WorkerHandle,
    compute_pool_config,
    join_recurse,
)
from perno.sys.thread import pthread_self


# ===-----------------------------------------------------------------------===#
# Helpers & `Send` Wrappers
# ===-----------------------------------------------------------------------===#


@inline(.always)
def _keep_alive(p: MutOpaquePointer[MutUnsafeUntrackedOrigin]):
    inlined_assembly[
        "", NoneType, constraints="r,~{memory}", has_side_effect=True
    ](p)


def _fnv1a_64(s: String) -> UInt64:
    var h: UInt64 = 14695981039346656037
    var bytes = s.as_bytes()
    for i in range(len(bytes)):
        h ^= UInt64(bytes[i])
        h *= 1099511628211
    return h


def _percentile_ns(mut samples: List[UInt64], pct: Int) -> UInt64:
    """Simple insertion-sort percentile helper (sample counts <= 1024)."""
    var n = len(samples)
    if n == 0:
        return UInt64(0)
    for i in range(1, n):
        var key = samples[i]
        var j = i - 1
        while j >= 0 and samples[j] > key:
            samples[j + 1] = samples[j]
            j -= 1
        samples[j + 1] = key
    var idx = (n - 1) * pct // 100
    return samples[idx]


def _count_unique_u64(values: List[UInt64]) -> Int:
    var unique = List[UInt64]()
    for i in range(len(values)):
        var v = values[i]
        var seen = False
        for j in range(len(unique)):
            if unique[j] == v:
                seen = True
                break
        if not seen:
            unique.append(v)
    return len(unique)


struct SnapshotData(Deinitable, Movable):
    var version: UInt64
    var entries: List[UInt64]
    var checksum: UInt64

    def __init__(out self, version: UInt64, count: Int):
        self.version = version
        self.entries = List[UInt64](capacity=count)
        var chk: UInt64 = version
        for i in range(count):
            var v = UInt64(i) * UInt64(2654435761) ^ version
            self.entries.append(v)
            chk ^= v + UInt64(i)
        self.checksum = chk

    def verify_checksum(self) -> UInt64:
        var chk: UInt64 = self.version
        for i in range(len(self.entries)):
            chk ^= self.entries[i] + UInt64(i)
        return chk


struct SendFrozenSnapshot(Copyable, Deinitable, Movable, Send, Sync):
    """Bridges `mo_check.ir.sync.FrozenArc` to `perno.spi.{Send,Sync}`."""

    var arc: FrozenArc[SnapshotData]

    def __init__(out self, arc: FrozenArc[SnapshotData]):
        self.arc = arc


# ===-----------------------------------------------------------------------===#
# Section 1: Linux Proactor Probe
# ===-----------------------------------------------------------------------===#


def probe_linux_proactor(mut io_uring_ok: Bool, mut epoll_fallback_ok: Bool):
    io_uring_ok = False
    epoll_fallback_ok = False
    try:
        var kind = probe_linux_proactor_kind(ProactorConfig())
        io_uring_ok = kind == LinuxProactorKind.IO_URING
        print(
            "[S0-0] probe_linux_proactor_kind(default) ->",
            "IO_URING" if io_uring_ok else "EPOLL",
        )
    except err:
        print("[S0-0] probe_linux_proactor_kind(default) failed:", err)

    try:
        var kind_fb = probe_linux_proactor_kind(
            ProactorConfig(allow_epoll_fallback=True)
        )
        epoll_fallback_ok = (
            kind_fb == LinuxProactorKind.EPOLL
            or kind_fb == LinuxProactorKind.IO_URING
        )
        print(
            "[S0-0] probe_linux_proactor_kind(allow_epoll_fallback=True) ->",
            "IO_URING" if kind_fb == LinuxProactorKind.IO_URING else "EPOLL",
        )
    except err:
        print(
            "[S0-0] probe_linux_proactor_kind(allow_epoll_fallback=True) failed:",
            err,
        )


# ===-----------------------------------------------------------------------===#
# Section 2: `FrozenArc[T]` Immutable Snapshots Across Tasks & Channels
# ===-----------------------------------------------------------------------===#


def test_frozen_arc_sharing(clock: CalibratedClock) raises:
    comptime N_ENTRIES = 4096
    comptime N_TASKS = 256
    var snap = FrozenArc[SnapshotData](SnapshotData(UInt64(7), N_ENTRIES))
    var expected_chk = snap.get().checksum
    assert_equal(snap.get().verify_checksum(), expected_chk)
    assert_equal(snap.strong_count(), UInt64(1))

    var t0 = clock.now_ns()
    var ok_count = Atomic[Int](0)
    var ok_ptr = Pointer(to=ok_count).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var snap_ptr = Pointer(to=snap).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var mismatches = Atomic[Int](0)
    var mm_ptr = Pointer(to=mismatches).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()

    with ComputePool(compute_pool_config(num_threads=4)) as pool:

        def _reader(
            lo: Int, hi: Int
        ) {imm snap_ptr, imm expected_chk, imm ok_ptr, imm mm_ptr}:
            var local = snap_ptr[]
            if not (local is snap_ptr[]):
                _ = mm_ptr[].fetch_add[ordering=.relaxed](1)
                return
            var sc = local.strong_count()
            if sc < UInt64(2):
                _ = mm_ptr[].fetch_add[ordering=.relaxed](1)
                return
            for _ in range(lo, hi):
                if local.get().verify_checksum() != expected_chk:
                    _ = mm_ptr[].fetch_add[ordering=.relaxed](1)
                else:
                    _ = ok_ptr[].fetch_add[ordering=.relaxed](1)

        pool[].parallel_for_chunks(0, N_TASKS, 8, _reader)

    var dt_ns = clock.now_ns() - t0
    assert_equal(mismatches.load[ordering=.acquire](), 0)
    assert_equal(ok_count.load[ordering=.acquire](), N_TASKS)
    assert_equal(snap.strong_count(), UInt64(1))

    # Also test zero-copy transfer through `OneshotChannel` inside `sim_run`.
    def _send_snap(mut io: FiberIo[SimProactor]) raises -> Bool:
        var orig = FrozenArc[SnapshotData](SnapshotData(UInt64(42), 128))
        var orig_chk = orig.get().checksum
        var tx, rx = oneshot_channel[SendFrozenSnapshot]()
        var tx_slot = Optional(tx^)
        var tx_p = Pointer(to=tx_slot).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var grp = IoGroup[FiberIo[SimProactor]]()

        def _producer(
            mut pio: FiberIo[SimProactor],
        ) raises {var tx_p, imm orig}:
            pio.yield_now()
            if tx_p[]:
                var sender = tx_p[].take()
                sender^.send(SendFrozenSnapshot(orig))

        grp.spawn(io, _producer)
        var got = io.async_op(rx^)
        grp^.wait_all_raising(io)
        _ = tx_slot^
        var same_alloc = got.arc is orig
        var sc_live = orig.strong_count()
        var chk_ok = got.arc.get().checksum == orig_chk
        _ = got^
        var sc_after = orig.strong_count()
        return (
            same_alloc
            and chk_ok
            and sc_live == UInt64(2)
            and sc_after == UInt64(1)
        )

    var sim_res = sim_run(_send_snap, seed=UInt64(0xFA01))
    assert_true(sim_res.value)
    assert_true(sim_res.zero_leaks)
    assert_equal(sim_res.open_fds, 0)

    # Single-threaded clone + checksum-free read benchmark.
    var b0 = clock.now_ns()
    var acc: UInt64 = 0
    comptime BENCH_ITERS = 200_000
    for i in range(BENCH_ITERS):
        var c = snap
        acc ^= c.get().entries[i & (N_ENTRIES - 1)]
    var bench_ns = clock.now_ns() - b0
    var ns_per_op = Float64(bench_ns) / Float64(BENCH_ITERS)
    assert_true(acc != UInt64(0) or BENCH_ITERS == 0)
    assert_equal(snap.strong_count(), UInt64(1))
    print(
        "[S0-1] FrozenArc OK: parallel_reads=",
        ok_count.load[ordering=.acquire](),
        "parallel_ms=",
        Float64(dt_ns) / 1_000_000.0,
        "clone_read_ns_per_op=",
        ns_per_op,
        "oneshot_zero_copy=True",
    )


# ===-----------------------------------------------------------------------===#
# Section 3: Sharded Concurrent Interner (`SpinLock` & `AsyncRwLock`)
# ===-----------------------------------------------------------------------===#

comptime INTERNER_SHARDS: Int = 16
comptime INTERNER_SHARD_MASK: UInt64 = UInt64(INTERNER_SHARDS - 1)


@align(64)
struct _InternShard(Defaultable, Deinitable, not Movable):
    """Cache-line-aligned append-only interner shard guarded by `SpinLock`."""

    var lock: SpinLock
    var by_text: Dict[String, UInt32]
    var by_id: List[String]
    var shard_id: UInt32

    def __init__(out self):
        self.lock = SpinLock()
        self.by_text = Dict[String, UInt32]()
        self.by_id = List[String]()
        self.shard_id = 0

    def __init__(out self, shard_id: UInt32):
        self.lock = SpinLock()
        self.by_text = Dict[String, UInt32]()
        self.by_id = List[String]()
        self.shard_id = shard_id


struct ShardedInterner(Deinitable, not Movable, Sync):
    """16-shard append-only concurrent string interner (IDs never reused)."""

    var _shards: Array[
        Optional[MutPointer[_InternShard, MutUnsafeUntrackedOrigin]],
        INTERNER_SHARDS,
    ]

    def __init__(out self):
        self._shards = Array[
            Optional[MutPointer[_InternShard, MutUnsafeUntrackedOrigin]],
            INTERNER_SHARDS,
        ](fill=None)
        for i in range(INTERNER_SHARDS):
            var ptr = alloc(Layout[_InternShard](length=1)).unsafe_leak()
            var sid = UInt32(i)

            def _init_shard() {imm sid} -> _InternShard:
                return _InternShard(sid)

            ptr.unsafe_write(init_with=_init_shard)
            self._shards[i] = Optional(ptr)

    def __deinit__(deinit self):
        for i in range(INTERNER_SHARDS):
            if case .some(ptr) = self._shards[i]:
                ptr.unsafe_deinit_pointee()
                dealloc(
                    Allocation(
                        unsafe_owned_ptr=ptr,
                        layout=Layout[_InternShard](length=1),
                    )
                )

    @inline(.always)
    @staticmethod
    def _shard_for(s: String) -> Int:
        return Int(_fnv1a_64(s) & INTERNER_SHARD_MASK)

    def intern(self, s: String) -> UInt32:
        var sidx = Self._shard_for(s)
        var shard = self._shards[sidx].value()
        shard[].lock.lock()
        if case .some(existing) = shard[].by_text.find(s):
            shard[].lock.unlock()
            return existing
        var local_id = UInt32(len(shard[].by_id))
        var global_id = (shard[].shard_id << UInt32(24)) | local_id
        shard[].by_id.append(s)
        shard[].by_text[s] = global_id
        shard[].lock.unlock()
        return global_id

    def resolve(self, id: UInt32) raises -> String:
        var sidx = Int(id >> UInt32(24))
        var local_id = Int(id & UInt32(0x00FF_FFFF))
        if sidx < 0 or sidx >= INTERNER_SHARDS:
            raise Error("invalid interner shard id")
        var shard = self._shards[sidx].value()
        shard[].lock.lock()
        if local_id < 0 or local_id >= len(shard[].by_id):
            shard[].lock.unlock()
            raise Error("invalid interner local id")
        var out = shard[].by_id[local_id]
        shard[].lock.unlock()
        return out^

    def total_count(self) -> Int:
        var total = 0
        for i in range(INTERNER_SHARDS):
            var shard = self._shards[i].value()
            shard[].lock.lock()
            total += len(shard[].by_id)
            shard[].lock.unlock()
        return total


struct _RwInternShard(Defaultable, Deinitable, not Movable):
    """Append-only interner shard guarded by `AsyncRwLock` for read-heavy paths."""

    var lock: AsyncRwLock
    var by_text: Dict[String, UInt32]
    var by_id: List[String]

    def __init__(out self):
        self.lock = AsyncRwLock()
        self.by_text = Dict[String, UInt32]()
        self.by_id = List[String]()

    def intern_sync(mut self, s: String) -> UInt32:
        # Fast shared-read check (spins briefly only if write-locked).
        while True:
            if case .some(var rg) = self.lock.try_read():
                var found = self.by_text.find(s)
                _ = rg^
                if case .some(id) = found:
                    return id
                break
        # Miss: acquire exclusive write lock and double-check.
        while True:
            if case .some(var wg) = self.lock.try_write():
                if case .some(id2) = self.by_text.find(s):
                    _ = wg^
                    return id2
                var new_id = UInt32(len(self.by_id))
                self.by_id.append(s)
                self.by_text[s] = new_id
                _ = wg^
                return new_id


def test_sharded_interner(clock: CalibratedClock) raises:
    var interner = ShardedInterner()
    var ip = Pointer(to=interner).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()

    # Pre-build keys so benchmarks measure interner + locking, not String formatting.
    comptime SHARED_KEYS = 512
    comptime TOTAL_OPS = 16_000
    var shared_keys = List[String](capacity=SHARED_KEYS)
    for i in range(SHARED_KEYS):
        shared_keys.append(String(t"sym_{i}_mojo_lsp"))
    var sk_ptr = Pointer(to=shared_keys).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()

    # 1. Single-threaded sanity + monotonic non-reused IDs.
    var id_a1 = interner.intern("alpha")
    var id_b = interner.intern("beta")
    var id_a2 = interner.intern("alpha")
    assert_equal(id_a1, id_a2)
    assert_true(id_a1 != id_b)
    assert_equal(interner.resolve(id_a1), "alpha")
    assert_equal(interner.resolve(id_b), "beta")
    var base_count = interner.total_count()
    assert_equal(base_count, 2)

    # 2. Concurrent insert + lookup across 4 `ComputePool` worker threads.
    var recorded_ids = List[UInt32](length=TOTAL_OPS, fill=UInt32(0))
    var rec_ptr = Pointer(to=recorded_ids).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var t0 = clock.now_ns()

    with ComputePool(compute_pool_config(num_threads=4)) as pool:

        def _intern_chunk(
            lo: Int, hi: Int
        ) {imm ip, imm sk_ptr, imm rec_ptr}:
            for idx in range(lo, hi):
                var key_idx = idx % SHARED_KEYS
                rec_ptr[][idx] = ip[].intern(sk_ptr[][key_idx])

        pool[].parallel_for_chunks(0, TOTAL_OPS, 250, _intern_chunk)

    var dt_ns = clock.now_ns() - t0
    assert_equal(interner.total_count(), base_count + SHARED_KEYS)
    # Verify every occurrence of key_idx produced the exact same global ID.
    for k in range(SHARED_KEYS):
        var first = recorded_ids[k]
        assert_equal(interner.resolve(first), shared_keys[k])
        var idx = k + SHARED_KEYS
        while idx < TOTAL_OPS:
            assert_equal(recorded_ids[idx], first)
            idx += SHARED_KEYS

    # 3. `AsyncRwLock` single-shard read/write comparison (4 threads).
    var rw_shard = _RwInternShard()
    var rwp = Pointer(to=rw_shard).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var rw_ids = List[UInt32](length=TOTAL_OPS, fill=UInt32(0))
    var rwi_ptr = Pointer(to=rw_ids).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var rw_t0 = clock.now_ns()
    with ComputePool(compute_pool_config(num_threads=4)) as pool:

        def _rw_chunk(lo: Int, hi: Int) {imm rwp, imm sk_ptr, imm rwi_ptr}:
            for idx in range(lo, hi):
                rwi_ptr[][idx] = rwp[].intern_sync(sk_ptr[][idx % SHARED_KEYS])

        pool[].parallel_for_chunks(0, TOTAL_OPS, 250, _rw_chunk)
    var rw_dt_ns = clock.now_ns() - rw_t0
    _keep_alive(sk_ptr.unsafe_bitcast[NoneType]())
    assert_equal(len(shared_keys), SHARED_KEYS)
    assert_equal(len(rw_shard.by_id), SHARED_KEYS)
    for k in range(SHARED_KEYS):
        assert_equal(rw_ids[k], rw_ids[k + SHARED_KEYS])

    # 4. Also verify `AsyncRwLock` fiber-native awaiting inside `sim_run`.
    def _rw_fiber_test(mut io: FiberIo[SimProactor]) raises -> Int:
        var lock = AsyncRwLock()
        var lp = Pointer(to=lock).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        var order = List[Int]()
        var op = Pointer(to=order).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var grp = IoGroup[FiberIo[SimProactor]]()

        # Hold write lock briefly in fiber 1; fiber 2 parks via `io.async_op(lock.read())`.
        def _writer(mut wio: FiberIo[SimProactor]) raises {imm lp, imm op}:
            var wg = wio.async_op(lp[].write())
            op[].append(1)
            wio.sleep(Duration.ms(5))
            op[].append(2)
            _ = wg^

        def _reader(mut rio: FiberIo[SimProactor]) raises {imm lp, imm op}:
            rio.yield_now()
            var rg = rio.async_op(lp[].read())
            op[].append(3)
            _ = rg^

        grp.spawn(io, _writer)
        grp.spawn(io, _reader)
        grp^.wait_all_raising(io)
        _keep_alive(lp.unsafe_bitcast[NoneType]())
        assert_false(lock.is_locked())
        assert_equal(len(order), 3)
        assert_equal(order[0], 1)
        assert_equal(order[1], 2)
        assert_equal(order[2], 3)
        return len(order)

    var rw_sim = sim_run(_rw_fiber_test, seed=UInt64(0xB001))
    assert_equal(rw_sim.value, 3)
    assert_true(rw_sim.zero_leaks)
    assert_equal(rw_sim.open_fds, 0)

    var spin_ns_op = Float64(dt_ns) / Float64(TOTAL_OPS)
    var spin_mops = Float64(TOTAL_OPS) / (Float64(dt_ns) / 1000.0)
    var rw_ns_op = Float64(rw_dt_ns) / Float64(TOTAL_OPS)
    print(
        "[S0-2] ShardedInterner OK: shards=",
        INTERNER_SHARDS,
        "unique=",
        SHARED_KEYS,
        "ops=",
        TOTAL_OPS,
        "spin_ns_per_op=",
        spin_ns_op,
        "spin_mops=",
        spin_mops,
        "rwlock_1shard_ns_per_op=",
        rw_ns_op,
    )


# ===-----------------------------------------------------------------------===#
# Section 4: In-Flight Query Deduplication (`OneshotChannel` in `FiberExecutor`)
# ===-----------------------------------------------------------------------===#


struct _InFlightEntry(Deinitable, Movable):
    var waiters: List[OneshotSender[SendFrozenSnapshot]]

    def __init__(out self):
        self.waiters = List[OneshotSender[SendFrozenSnapshot]]()

    def __init__(out self, *, deinit move: Self):
        self.waiters = move.waiters^


struct InFlightQueryCache(Deinitable, not Movable):
    """Single-flight query deduplicator backed by `OneshotChannel`."""

    var lock: SpinLock
    var completed: Dict[UInt64, SendFrozenSnapshot]
    var inflight: Dict[UInt64, _InFlightEntry]
    var compute_calls: Atomic[Int]
    var waiter_parks: Atomic[Int]
    var cache_hits: Atomic[Int]
    var leader_tid: UInt
    var waiter_tid: UInt

    def __init__(out self):
        self.lock = SpinLock()
        self.completed = Dict[UInt64, SendFrozenSnapshot]()
        self.inflight = Dict[UInt64, _InFlightEntry]()
        self.compute_calls = Atomic[Int](0)
        self.waiter_parks = Atomic[Int](0)
        self.cache_hits = Atomic[Int](0)
        self.leader_tid = 0
        self.waiter_tid = 0

    def query(
        mut self,
        mut io: FiberIo[SimProactor],
        key: UInt64,
        simulate_fail: Bool = False,
        sleep_ms: Int = 5,
    ) raises IoError -> SendFrozenSnapshot:
        var my_tid = pthread_self()
        self.lock.lock()
        if case .some(cached) = self.completed.find(key):
            _ = self.cache_hits.fetch_add[ordering=.relaxed](1)
            self.lock.unlock()
            return cached.copy()

        if key in self.inflight:
            var tx, rx = oneshot_channel[SendFrozenSnapshot]()
            try:
                self.inflight[key].waiters.append(tx^)
            except:
                self.lock.unlock()
                raise IoError.INVAL
            _ = self.waiter_parks.fetch_add[ordering=.relaxed](1)
            self.waiter_tid = my_tid
            self.lock.unlock()
            # Park fiber on `OneshotReceiver` inside `FiberExecutor` (does NOT block OS thread!).
            return io.async_op(rx^)

        self.inflight[key] = _InFlightEntry()
        self.leader_tid = my_tid
        self.lock.unlock()

        # Leader executes the query cooperatively without holding `self.lock`.
        _ = self.compute_calls.fetch_add[ordering=.relaxed](1)
        if sleep_ms > 0:
            io.sleep(Duration.ms(sleep_ms))
        else:
            io.yield_now()

        if simulate_fail:
            var entry: _InFlightEntry
            self.lock.lock()
            try:
                entry = self.inflight.pop(key)
            except:
                self.lock.unlock()
                raise IoError.INVAL
            self.lock.unlock()
            # Closing waiters without sending propagates `IoError.CANCELED`.
            while len(entry.waiters) > 0:
                var w = entry.waiters.pop()
                w^.close()
            raise IoError.CANCELED

        var result = SendFrozenSnapshot(
            FrozenArc[SnapshotData](SnapshotData(key, 64))
        )
        var done_entry: _InFlightEntry
        self.lock.lock()
        self.completed[key] = result.copy()
        try:
            done_entry = self.inflight.pop(key)
        except:
            self.lock.unlock()
            raise IoError.INVAL
        self.lock.unlock()
        while len(done_entry.waiters) > 0:
            var w = done_entry.waiters.pop()
            w^.send(result.copy())
        return result^


def test_inflight_dedup(clock: CalibratedClock) raises:
    # 4a. 4 concurrent fibers requesting the same key -> compute runs ONCE.
    def _dedup_4way(mut io: FiberIo[SimProactor]) raises -> Int:
        var cache = InFlightQueryCache()
        var cp = Pointer(to=cache).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var results = List[Optional[SendFrozenSnapshot]](length=4, fill=None)
        var rp = Pointer(to=results).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var grp = IoGroup[FiberIo[SimProactor]]()

        for i in range(4):
            var slot = i

            def _worker(
                mut wio: FiberIo[SimProactor],
                var args: Tuple[
                    MutPointer[InFlightQueryCache, MutUnsafeUntrackedOrigin],
                    MutPointer[
                        List[Optional[SendFrozenSnapshot]],
                        MutUnsafeUntrackedOrigin,
                    ],
                    Int,
                ],
            ) raises:
                var w_cp = args[0]
                var w_rp = args[1]
                var w_slot = args[2]
                if w_slot > 0:
                    wio.sleep(Duration.ms(1))
                w_rp[][w_slot] = Optional(
                    w_cp[].query(
                        wio, UInt64(1001), simulate_fail=False, sleep_ms=10
                    )
                )

            grp.spawn(io, (cp, rp, slot), _worker)

        grp^.wait_all_raising(io)

        assert_equal(cache.compute_calls.load[ordering=.acquire](), 1)
        assert_equal(cache.waiter_parks.load[ordering=.acquire](), 3)
        assert_equal(len(cache.inflight), 0)
        assert_equal(cache.leader_tid, cache.waiter_tid)

        var r0 = results[0].value().copy()
        var expected_chk = r0.arc.get().checksum
        for i in range(4):
            var ri = results[i].value().copy()
            assert_true(ri.arc is r0.arc)
            assert_equal(ri.arc.get().checksum, expected_chk)

        # Subsequent call hits completed cache without recomputing.
        var r_hit = cache.query(io, UInt64(1001), False, 5)
        assert_true(r_hit.arc is r0.arc)
        assert_equal(cache.compute_calls.load[ordering=.acquire](), 1)
        assert_equal(cache.cache_hits.load[ordering=.acquire](), 1)

        # 4b. Failure propagation: leader fails & closes OneshotSender -> waiter gets CANCELED.
        var leader_canceled = False
        var waiter_canceled = False
        var lc_p = Pointer(to=leader_canceled).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var wc_p = Pointer(to=waiter_canceled).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var grp2 = IoGroup[FiberIo[SimProactor]]()

        def _fail_leader(
            mut wio: FiberIo[SimProactor],
        ) raises {imm cp, imm lc_p}:
            try:
                _ = cp[].query(wio, UInt64(2002), simulate_fail=True, sleep_ms=10)
            except err:
                lc_p[] = err == IoError.CANCELED

        def _fail_waiter(
            mut wio: FiberIo[SimProactor],
        ) raises {imm cp, imm wc_p}:
            wio.sleep(Duration.ms(1))
            try:
                _ = cp[].query(wio, UInt64(2002), simulate_fail=False, sleep_ms=10)
            except err:
                wc_p[] = err == IoError.CANCELED

        grp2.spawn(io, _fail_leader)
        grp2.spawn(io, _fail_waiter)
        grp2^.wait_all_raising(io)

        assert_true(leader_canceled)
        assert_true(waiter_canceled)
        assert_equal(len(cache.inflight), 0)
        assert_equal(cache.compute_calls.load[ordering=.acquire](), 2)
        return cache.compute_calls.load[ordering=.acquire]()

    var dedup_res = sim_run(_dedup_4way, seed=UInt64(0xDED0))
    assert_equal(dedup_res.value, 2)
    assert_true(dedup_res.zero_leaks)
    assert_equal(dedup_res.open_fds, 0)

    # 4c. Benchmark: 500 2-fiber deduplicated pairs on `FiberExecutor` (yield_now).
    var t0 = clock.now_ns()

    def _dedup_bench(mut io: FiberIo[SimProactor]) raises -> Int:
        var cache = InFlightQueryCache()
        var cp = Pointer(to=cache).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        comptime PAIRS = 500
        for p in range(PAIRS):
            var key = UInt64(10_000 + p)
            var grp = IoGroup[FiberIo[SimProactor]]()

            def _a(mut wio: FiberIo[SimProactor]) raises {imm cp, imm key}:
                _ = cp[].query(wio, key, simulate_fail=False, sleep_ms=0)

            def _b(mut wio: FiberIo[SimProactor]) raises {imm cp, imm key}:
                _ = cp[].query(wio, key, simulate_fail=False, sleep_ms=0)

            grp.spawn(io, _a)
            grp.spawn(io, _b)
            grp^.wait_all_raising(io)
        assert_equal(cache.compute_calls.load[ordering=.acquire](), PAIRS)
        assert_equal(cache.waiter_parks.load[ordering=.acquire](), PAIRS)
        return cache.waiter_parks.load[ordering=.acquire]()

    var bench_res = sim_run(_dedup_bench, seed=UInt64(0xDED1))
    var dt_ns = clock.now_ns() - t0
    assert_equal(bench_res.value, 500)
    assert_true(bench_res.zero_leaks)
    assert_equal(bench_res.open_fds, 0)
    var us_per_pair = Float64(dt_ns) / 1000.0 / 500.0
    print(
        "[S0-3] InFlightDedup OK: 4way_computes=1 4way_parks=3"
        " fail_cancel=True same_os_thread=True"
        " bench_500pairs_us_per_pair=",
        us_per_pair,
    )


# ===-----------------------------------------------------------------------===#
# Section 5: `ComputePool` Work-Stealing, `TaskPriority`, & `StopSource`
# ===-----------------------------------------------------------------------===#


def _fib_work(n: Int) -> UInt64:
    """Bounded CPU work unit for work-stealing & cancellation tests."""
    var a: UInt64 = 1
    var b: UInt64 = 2
    for _ in range(n):
        var c = a + b
        a = b
        b = c ^ (a >> UInt64(3))
    return b


def _sum_range_recursive(mut ctx: ComputeCtx, bounds: Tuple[Int, Int]) -> UInt64:
    var lo = bounds[0]
    var hi = bounds[1]
    var n = hi - lo
    if n <= 1024:
        var acc: UInt64 = 0
        for i in range(lo, hi):
            acc += UInt64(i) * UInt64(3) + UInt64(1)
        return acc
    var mid = lo + (n // 2)
    var pair = join_recurse(ctx, _sum_range_recursive, (lo, mid), (mid, hi))
    return pair[0] + pair[1]


def test_compute_pool_priority_and_cancel(clock: CalibratedClock) raises:
    # 5a. `ComputePool` work-stealing across 4 threads.
    var tids = List[UInt64](length=256, fill=UInt64(0))
    var tids_ptr = Pointer(to=tids).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var work_sum = Atomic[UInt64](0)
    var ws_ptr = Pointer(to=work_sum).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()

    var t0 = clock.now_ns()
    with ComputePool(compute_pool_config(num_threads=4)) as pool:

        def _chunk_work(lo: Int, hi: Int) {imm tids_ptr, imm ws_ptr}:
            var my_tid = UInt64(pthread_self())
            var acc: UInt64 = 0
            for i in range(lo, hi):
                tids_ptr[][i] = my_tid
                acc += _fib_work(1500)
            _ = ws_ptr[].fetch_add[ordering=.relaxed](acc)

        pool[].parallel_for_chunks(0, 256, 4, _chunk_work)

        # Verify `parallel_reduce` parity.
        def _map_sum(lo: Int, hi: Int) -> UInt64:
            var s: UInt64 = 0
            for i in range(lo, hi):
                s += UInt64(i) * UInt64(3) + UInt64(1)
            return s

        def _add(a: UInt64, b: UInt64) -> UInt64:
            return a + b

        comptime N_SUM = 65_536
        var par_sum = pool[].parallel_reduce(
            0, N_SUM, UInt64(0), _map_sum, _add, min_chunk=1024
        )
        def _rec_entry(mut ctx: ComputeCtx) -> UInt64:
            return _sum_range_recursive(ctx, (0, N_SUM))

        var rec_sum = pool[].compute(_rec_entry)
        var exp_sum: UInt64 = 0
        for i in range(N_SUM):
            exp_sum += UInt64(i) * UInt64(3) + UInt64(1)
        assert_equal(par_sum, exp_sum)
        assert_equal(rec_sum, exp_sum)

        # Verify `TaskPriority.LATENCY` on pure `ComputePool`.
        def _lat_work(mut ctx: ComputeCtx) -> UInt64:
            return _fib_work(100)

        var lat_val = pool[].compute_with_priority(
            TaskPriority.LATENCY,
            _lat_work,
            shard_idx=0,
        )
        assert_true(lat_val != UInt64(0))

    var steal_ms = Float64(clock.now_ns() - t0) / 1_000_000.0
    var unique_threads = _count_unique_u64(tids)
    assert_true(unique_threads >= 2)
    assert_true(work_sum.load[ordering=.acquire]() != UInt64(0))

    # 5b. Hybrid `Runtime[NoopProactor]` P-core (`LATENCY`) vs E-core (`BACKGROUND`).
    var p_tid: UInt64
    var e_tid: UInt64
    var lat_samples = List[UInt64](capacity=200)
    var hybrid_cfg = RuntimeConfig(
        num_p_shards=2,
        num_e_workers=2,
        enable_ecore_offload=True,
    )
    with Runtime[NoopProactor](hybrid_cfg) as hrt:
        def _get_tid(mut ctx: ComputeCtx) -> UInt64:
            return UInt64(pthread_self())

        def _noop_one(mut ctx: ComputeCtx) -> Int:
            return 1

        p_tid = hrt[].compute_with_priority(
            TaskPriority.LATENCY,
            _get_tid,
            shard_idx=0,
        )
        e_tid = hrt[].compute_with_priority(
            TaskPriority.BACKGROUND,
            _get_tid,
            shard_idx=0,
        )
        assert_true(p_tid != e_tid)

        for _ in range(200):
            var s0 = clock.now_ns()
            var v = hrt[].compute_with_priority(
                TaskPriority.LATENCY,
                _noop_one,
                shard_idx=0,
            )
            var s1 = clock.now_ns()
            assert_equal(v, 1)
            lat_samples.append(s1 - s0)

    var p50_us = Float64(_percentile_ns(lat_samples, 50)) / 1000.0
    var p95_us = Float64(_percentile_ns(lat_samples, 95)) / 1000.0

    # 5c. `StopSource` / `StopToken` cancellation in `ComputePool` + `FiberIo`.
    var stop_src = StopSource()
    var tok = stop_src.token()
    var iters_done = Atomic[Int](0)
    var iters_ptr = Pointer(to=iters_done).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var task_stopped = Atomic[UInt8](0)
    var ts_ptr = Pointer(to=task_stopped).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var cancel_t0 = clock.now_ns()

    with ComputePool(compute_pool_config(num_threads=2)) as cpool:
        def _cancellable_task(
            mut fio: FiberIo[NoopProactor],
        ) raises {imm tok, imm iters_ptr, imm ts_ptr}:
            var max_iters = 5_000_000
            for i in range(max_iters):
                if tok.stop_requested():
                    ts_ptr[].store[ordering=.release](UInt8(1))
                    return
                _ = _fib_work(20)
                if (i & 255) == 0:
                    iters_ptr[].store[ordering=.relaxed](i)
            iters_ptr[].store[ordering=.relaxed](max_iters)

        var handle = cpool[].spawn_fiber_on_shard(
            shard_idx=0,
            func=_cancellable_task,
        )
        # Wait until worker starts making progress, then trigger `StopSource`.
        while iters_done.load[ordering=.acquire]() < 256:
            pass
        var wh = WorkerHandle.standalone()
        var transitioned = stop_src.request_stop(wh)
        assert_true(transitioned)
        handle^.join()

    var cancel_ms = Float64(clock.now_ns() - cancel_t0) / 1_000_000.0
    assert_equal(task_stopped.load[ordering=.acquire](), UInt8(1))
    assert_true(iters_done.load[ordering=.acquire]() < 5_000_000)

    # Also test `WithStopToken(SleepSender(10s), tok)` inside `FiberIo[SimProactor]`.
    def _stop_sleep_sim(mut io: FiberIo[SimProactor]) raises -> Bool:
        var s = StopSource()
        var sp = Pointer(to=s).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        var stopped = False
        var stp = Pointer(to=stopped).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var grp = IoGroup[FiberIo[SimProactor]]()

        def _sleeper(mut wio: FiberIo[SimProactor]) raises {imm sp, imm stp}:
            try:
                _ = wio.async_op(
                    WithStopToken(SleepSender(Duration.secs(10)), sp[].token())
                )
            except err:
                stp[] = err == IoError.STOPPED

        def _canceler(mut cio: FiberIo[SimProactor]) raises {imm sp}:
            cio.sleep(Duration.ms(15))
            _ = sp[].request_stop(cio.worker())

        grp.spawn(io, _sleeper)
        grp.spawn(io, _canceler)
        grp^.wait_all_raising(io)
        _keep_alive(sp.unsafe_bitcast[NoneType]())
        assert_true(s.stop_requested())
        return stopped

    var stop_sim = sim_run(_stop_sleep_sim, seed=UInt64(0xC001))
    assert_true(stop_sim.value)
    assert_true(stop_sim.zero_leaks)
    assert_equal(stop_sim.open_fds, 0)
    assert_true(stop_sim.virtual_now_ns < Duration.secs(1).as_ns())

    print(
        "[S0-4] ComputePool OK: unique_threads=",
        unique_threads,
        "steal_ms=",
        steal_ms,
        "p_e_distinct=",
        p_tid != e_tid,
        "latency_p50_us=",
        p50_us,
        "latency_p95_us=",
        p95_us,
        "cancel_iters=",
        iters_done.load[ordering=.acquire](),
        "cancel_ms=",
        cancel_ms,
    )


# ===-----------------------------------------------------------------------===#
# Section 6: Deterministic `SimProactor` Debounce Coalescing & Cancel Races
# ===-----------------------------------------------------------------------===#


struct _WheelDebounceState(Defaultable, not Movable):
    var hdr: IntrusiveOpHeader
    var node: TimerNode
    var fired_count: Int
    var pending_version: Int
    var last_fired_version: Int

    def __init__(out self):
        self.hdr = IntrusiveOpHeader(OpKind.TIMEOUT, Self._on_fire)
        self.node = TimerNode()
        self.fired_count = 0
        self.pending_version = 0
        self.last_fired_version = 0

    @staticmethod
    def _on_fire(
        hdr: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
        mut worker: WorkerHandle,
        res: Int32,
        flags: UInt32,
    ):
        _ = worker
        _ = res
        _ = flags
        var st = hdr.unsafe_bitcast[Self]()
        st[].fired_count += 1
        st[].last_fired_version = st[].pending_version


def _run_debounce_scenario(
    mut io: FiberIo[SimProactor],
    edit_gaps_ms: List[Int],
    debounce_ms: Int,
) raises -> Tuple[Int, Int, Int]:
    """Coalesces a burst of edits using `StopSource` + `TimeoutStopGuard`.

    Returns `(diag_runs, last_diag_version, cancelled_edits)`.
    """
    var diag_runs = 0
    var last_diag_ver = 0
    var cancelled_edits = 0
    var active_stop = Optional[
        MutPointer[StopSource, MutUnsafeUntrackedOrigin]
    ](None)

    var dr_p = Pointer(to=diag_runs).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var lv_p = Pointer(to=last_diag_ver).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var ce_p = Pointer(to=cancelled_edits).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var as_p = Pointer(to=active_stop).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()

    # Heap-allocate per-edit `StopSource` (not Movable) and keep alive until wait_all.
    var sources = List[
        MutPointer[StopSource, MutUnsafeUntrackedOrigin]
    ]()
    var grp = IoGroup[FiberIo[SimProactor]]()

    for i in range(len(edit_gaps_ms)):
        var gap = edit_gaps_ms[i]
        if gap > 0:
            io.sleep(Duration.ms(gap))
        var version = i + 1

        # Supersede prior pending debounce timer (if still armed).
        if case .some(prev_src) = as_p[]:
            _ = prev_src[].request_stop(io.worker())

        var src_ptr = alloc(Layout[StopSource](length=1)).unsafe_leak()

        def _mk_src() -> StopSource:
            return StopSource()

        src_ptr.unsafe_write(init_with=_mk_src)
        sources.append(src_ptr)
        as_p[] = Optional(src_ptr)

        def _debounced_job(
            mut wio: FiberIo[SimProactor],
            var args: Tuple[
                MutPointer[StopSource, MutUnsafeUntrackedOrigin],
                Int,
                Int,
                MutPointer[Int, MutUnsafeUntrackedOrigin],
                MutPointer[Int, MutUnsafeUntrackedOrigin],
                MutPointer[Int, MutUnsafeUntrackedOrigin],
            ],
        ) raises:
            var j_src = args[0]
            var j_ver = args[1]
            var j_deb = args[2]
            var j_dr = args[3]
            var j_lv = args[4]
            var j_ce = args[5]
            var tg = TimeoutStopGuard()
            if not tg.arm(
                wio.worker(),
                Duration.ms(j_deb),
                j_src[].token(),
            ):
                j_ce[] += 1
                tg.disarm(wio.worker())
                return
            var stopped = False
            try:
                _ = wio.async_op(
                    WithStopToken(
                        SleepSender(Duration.ms(j_deb + 50)),
                        tg.token(),
                    )
                )
            except err:
                stopped = err == IoError.STOPPED
            var timed_out = tg.was_timed_out()
            var outer_stopped = tg.was_outer_stopped()
            tg.disarm(wio.worker())
            if outer_stopped and not timed_out:
                j_ce[] += 1
            elif timed_out and not outer_stopped and stopped:
                j_dr[] += 1
                j_lv[] = j_ver
            else:
                # Boundary tie: outer stop won race after timer fired -> suppress stale diag.
                j_ce[] += 1

        grp.spawn(
            io,
            (src_ptr, version, debounce_ms, dr_p, lv_p, ce_p),
            _debounced_job,
        )

    grp^.wait_all_raising(io)
    for i in range(len(sources)):
        var sp = sources[i]
        sp.unsafe_deinit_pointee()
        dealloc(Allocation(unsafe_owned_ptr=sp, layout=Layout[StopSource](length=1)))
    return (diag_runs, last_diag_ver, cancelled_edits)


def test_sim_debounce_and_cancel_races(clock: CalibratedClock) raises:
    # 6a. Classic LSP burst: 5 edits at t=0,10,20,30,40ms with 50ms debounce.
    #     Expect EXACTLY 1 diagnostic run for version 5 at t~90ms.
    def _burst(mut io: FiberIo[SimProactor]) raises -> Tuple[Int, Int, Int]:
        var gaps = List[Int]()
        gaps.append(0)
        gaps.append(10)
        gaps.append(10)
        gaps.append(10)
        gaps.append(10)
        return _run_debounce_scenario(io, gaps, debounce_ms=50)

    var burst_res = sim_run(_burst, seed=UInt64(0xDB01), strict_fds=True)
    assert_equal(burst_res.value[0], 1)
    assert_equal(burst_res.value[1], 5)
    assert_equal(burst_res.value[2], 4)
    assert_true(burst_res.zero_leaks)
    assert_equal(burst_res.open_fds, 0)
    assert_true(burst_res.virtual_now_ns >= Duration.ms(85).as_ns())

    # 6b. Direct `TimingWheel` debounce test (100 rapid reschedules -> 1 fire).
    var wheel = TimingWheel(UInt64(0))
    var st = _WheelDebounceState()
    var hdr_p = Pointer(to=st.hdr).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var tn_p = Pointer(to=st.node).unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var wh = WorkerHandle.standalone()
    var now_ns: UInt64 = 0
    var debounce_ns = Duration.ms(50).as_ns()
    for i in range(100):
        st.pending_version = i + 1
        wheel.insert(tn_p, hdr_p, debounce_ns, now_ns)
        now_ns += Duration.ms(10).as_ns()
        _ = wheel.advance(now_ns, wh)
    assert_equal(st.fired_count, 0)
    assert_equal(wheel.active_count(), 1)
    now_ns += Duration.ms(60).as_ns()
    var fired = wheel.advance(now_ns, wh)
    assert_equal(fired, 1)
    assert_equal(st.fired_count, 1)
    assert_equal(st.last_fired_version, 100)
    assert_equal(wheel.active_count(), 0)

    # 6c. 50-seed cancellation race stress (edits arriving right near 50ms deadline).
    var faults = SimFaultConfig(
        short_io_pct=UInt8(60),
        reorder_pct=UInt8(30),
        min_delay_ns=UInt64(500),
        max_delay_ns=UInt64(5_000),
    )
    var t0 = clock.now_ns()
    var total_diags = 0
    var total_cancels = 0
    var total_sim_ms: Float64 = 0.0
    var first_sig: Tuple[Int, Int, Int] = (0, 0, 0)
    var second_sig: Tuple[Int, Int, Int]

    for s in range(50):
        var seed = UInt64(0x51A0_2026) + UInt64(s)
        var g1 = 49 + (s % 3)  # 49ms, 50ms (exact tie!), 51ms
        var g2 = 10 + (s % 45)
        var g3 = 48 + (s % 5)

        def _race(
            mut io: FiberIo[SimProactor],
        ) raises {imm g1, imm g2, imm g3} -> Tuple[Int, Int, Int]:
            var gaps = List[Int]()
            gaps.append(0)
            gaps.append(g1)
            gaps.append(g2)
            gaps.append(g3)
            return _run_debounce_scenario(io, gaps, debounce_ms=50)

        var r = sim_run(_race, seed=seed, faults=faults, strict_fds=True)
        assert_true(r.zero_leaks)
        assert_equal(r.open_fds, 0)
        # Conservation invariant: every edit either triggered diag or was cancelled.
        assert_equal(r.value[0] + r.value[2], 4)
        total_diags += r.value[0]
        total_cancels += r.value[2]
        total_sim_ms += Float64(r.virtual_now_ns) / 1_000_000.0
        if s == 0:
            first_sig = r.value

    # Re-run seed 0 to assert exact determinism.
    def _race_repeat(
        mut io: FiberIo[SimProactor],
    ) raises -> Tuple[Int, Int, Int]:
        var gaps = List[Int]()
        gaps.append(0)
        gaps.append(49)
        gaps.append(10)
        gaps.append(48)
        return _run_debounce_scenario(io, gaps, debounce_ms=50)

    var r_rep = sim_run(
        _race_repeat,
        seed=UInt64(0x51A0_2026),
        faults=faults,
        strict_fds=True,
    )
    second_sig = r_rep.value
    assert_equal(first_sig[0], second_sig[0])
    assert_equal(first_sig[1], second_sig[1])
    assert_equal(first_sig[2], second_sig[2])
    assert_true(r_rep.zero_leaks)
    assert_equal(r_rep.open_fds, 0)

    var wall_ms = Float64(clock.now_ns() - t0) / 1_000_000.0
    print(
        "[S0-5] SimDebounce OK: burst_diags=1 burst_ver=5 burst_cancels=4"
        " wheel_fired=1 wheel_ver=100 seeds=50 total_diags=",
        total_diags,
        "total_cancels=",
        total_cancels,
        "sim_secs=",
        total_sim_ms / 1000.0,
        "wall_ms=",
        wall_ms,
        "deterministic=True zero_leaks=True open_fds=0",
    )


def main() raises:
    var clock = CalibratedClock()
    var t_start = clock.now_ns()

    var io_uring_ok = False
    var epoll_ok = False
    probe_linux_proactor(io_uring_ok, epoll_ok)
    test_frozen_arc_sharing(clock)
    test_sharded_interner(clock)
    test_inflight_dedup(clock)
    test_compute_pool_priority_and_cancel(clock)
    test_sim_debounce_and_cancel_races(clock)

    var total_ms = Float64(clock.now_ns() - t_start) / 1_000_000.0
    print("S0 PERNO RUNTIME SPIKE ALL PASS total_ms=", total_ms)
