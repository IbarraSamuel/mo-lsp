"""Unit tests for `mo_v4.query_db` (all 10 core invariants)."""

from std.collections import List, Optional
from std.memory import MutOpaquePointer, MutPointer, Pointer
from std.sys import argv, inlined_assembly

from _harness import (
    TestRunner,
    assert_equal,
    assert_false,
    assert_true,
)
from mo_v4.base.result import AnalysisResult, IndeterminateReason
from mo_v4.base.sync import CancelToken
from mo_v4.query_db import (
    QUERY_KIND_CHECK_BODY,
    QUERY_KIND_INPUT,
    QUERY_KIND_ITEM_TREE,
    QUERY_KIND_SIGNATURE,
    QUERY_KIND_USER_BASE,
    AsyncQueryCompute,
    CacheKey,
    DiskCache,
    DiskCacheStatus,
    Durability,
    FuelConfig,
    InFlightDedup,
    QueryDb,
    QueryEvaluator,
    QueryKey,
    QueryPayload,
    SendQueryPayload,
    ValueHash,
    compute_dep_fingerprint,
)
from perno import (
    Duration,
    FiberIo,
    IoError,
    IoGroup,
    StopSource,
    sim_run,
)
from perno.spi import Proactor, SimProactor


@inline(.always)
def _keep_alive(p: MutOpaquePointer[MutUnsafeUntrackedOrigin]):
    inlined_assembly[
        "", NoneType, constraints="r,~{memory}", has_side_effect=True
    ](p)


# ===-----------------------------------------------------------------------===#
# Test 1: Body edit cuts off cleanly (dependent queries skip recomputation)
# ===-----------------------------------------------------------------------===#


struct _CutoffEval(Copyable, Movable, QueryEvaluator):
    """Models `file_text -> item_tree_header -> typecheck_dependent`.

    Encoding: `file_text` is `(sig_id << 32) | body_id`.
    `item_tree_header` strips `body_id`, so body-only edits keep its hash identical.
    """

    var sig_key: QueryKey
    var file_key: QueryKey
    var dep_key: QueryKey

    def __init__(
        out self, file_key: QueryKey, sig_key: QueryKey, dep_key: QueryKey
    ):
        self.file_key = file_key
        self.sig_key = sig_key
        self.dep_key = dep_key

    def eval_query(
        mut self, mut db: QueryDb, key: QueryKey
    ) -> AnalysisResult[QueryPayload]:
        if key == self.sig_key:
            var text = db.read_input(self.file_key)
            if not text.is_known():
                return AnalysisResult[QueryPayload].indeterminate(text.reason)
            var sig_only = text.value.value().to_u64() >> UInt64(32)
            return AnalysisResult[QueryPayload].known(
                QueryPayload.from_u64(sig_only)
            )
        if key == self.dep_key:
            var sig = db.fetch(self.sig_key, self)
            if not sig.is_known():
                return AnalysisResult[QueryPayload].indeterminate(sig.reason)
            return AnalysisResult[QueryPayload].known(
                QueryPayload.from_u64(sig.value.value().to_u64() * UInt64(10))
            )
        return AnalysisResult[QueryPayload].indeterminate(
            IndeterminateReason.UNSUPPORTED_OP
        )


def test_body_edit_early_cutoff() raises:
    var db = QueryDb()
    var k_file = QueryKey.make(QUERY_KIND_INPUT, 1)
    var k_sig = QueryKey.make(QUERY_KIND_SIGNATURE, 1)
    var k_dep = QueryKey.make(QUERY_KIND_CHECK_BODY, 1)
    var ev = _CutoffEval(k_file, k_sig, k_dep)

    # Initial: sig=7, body=1
    assert_true(
        db.set_input_u64(k_file, (UInt64(7) << UInt64(32)) | UInt64(1), Durability.LOW)
    )
    var r1 = db.fetch(k_dep, ev)
    assert_true(r1.is_known())
    assert_equal(r1.value.value().to_u64(), UInt64(70))
    assert_equal(db.key_compute_count(k_sig), UInt64(1))
    assert_equal(db.key_compute_count(k_dep), UInt64(1))
    var dep_changed_at_v1 = r1.value.value().changed_at

    # Identical content hash does NOT bump revision at all.
    assert_false(
        db.set_input_u64(k_file, (UInt64(7) << UInt64(32)) | UInt64(1), Durability.LOW)
    )
    var rev_before_body_edit = db.current_revision()

    # Body-only edit: sig=7, body=999 -> sig recomputes, cuts off, dep skips!
    assert_true(
        db.set_input_u64(
            k_file, (UInt64(7) << UInt64(32)) | UInt64(999), Durability.LOW
        )
    )
    assert_equal(db.current_revision(), rev_before_body_edit + UInt64(1))

    var r2 = db.fetch(k_dep, ev)
    assert_true(r2.is_known())
    assert_equal(r2.value.value().to_u64(), UInt64(70))
    assert_equal(db.key_compute_count(k_sig), UInt64(2))
    assert_equal(
        db.key_compute_count(k_dep),
        UInt64(1),
        "dependent query must NOT recompute after early cutoff",
    )
    assert_equal(r2.value.value().changed_at, dep_changed_at_v1)
    assert_true(db.stats.early_cutoff_count >= UInt64(1))

    # Signature edit: sig=8, body=999 -> both sig and dep recompute.
    assert_true(
        db.set_input_u64(
            k_file, (UInt64(8) << UInt64(32)) | UInt64(999), Durability.LOW
        )
    )
    var r3 = db.fetch(k_dep, ev)
    assert_true(r3.is_known())
    assert_equal(r3.value.value().to_u64(), UInt64(80))
    assert_equal(db.key_compute_count(k_sig), UInt64(3))
    assert_equal(db.key_compute_count(k_dep), UInt64(2))


# ===-----------------------------------------------------------------------===#
# Test 2: LOW edit NEVER revalidates HIGH queries (check & compute count == 0)
# ===-----------------------------------------------------------------------===#


struct _DurabilityEval(Copyable, Movable, QueryEvaluator):
    var high_in: QueryKey
    var high_q: QueryKey
    var low_in: QueryKey
    var low_q: QueryKey

    def __init__(
        out self,
        high_in: QueryKey,
        high_q: QueryKey,
        low_in: QueryKey,
        low_q: QueryKey,
    ):
        self.high_in = high_in
        self.high_q = high_q
        self.low_in = low_in
        self.low_q = low_q

    def eval_query(
        mut self, mut db: QueryDb, key: QueryKey
    ) -> AnalysisResult[QueryPayload]:
        if key == self.high_q:
            var v = db.read_input(self.high_in)
            if not v.is_known():
                return AnalysisResult[QueryPayload].indeterminate(v.reason)
            return AnalysisResult[QueryPayload].known(
                QueryPayload.from_u64(v.value.value().to_u64() + UInt64(100))
            )
        if key == self.low_q:
            var v = db.read_input(self.low_in)
            if not v.is_known():
                return AnalysisResult[QueryPayload].indeterminate(v.reason)
            return AnalysisResult[QueryPayload].known(
                QueryPayload.from_u64(v.value.value().to_u64() + UInt64(1))
            )
        return AnalysisResult[QueryPayload].indeterminate(
            IndeterminateReason.UNSUPPORTED_OP
        )


def test_low_edit_skips_high_queries() raises:
    var db = QueryDb()
    var k_hi_in = QueryKey.make(QUERY_KIND_INPUT, 10)
    var k_hi_q = QueryKey.make(QUERY_KIND_ITEM_TREE, 10)
    var k_lo_in = QueryKey.make(QUERY_KIND_INPUT, 20)
    var k_lo_q = QueryKey.make(QUERY_KIND_CHECK_BODY, 20)
    var ev = _DurabilityEval(k_hi_in, k_hi_q, k_lo_in, k_lo_q)

    _ = db.set_input_u64(k_hi_in, UInt64(5), Durability.HIGH)
    _ = db.set_input_u64(k_lo_in, UInt64(1), Durability.LOW)

    assert_equal(db.fetch(k_hi_q, ev).value.value().to_u64(), UInt64(105))
    assert_equal(db.fetch(k_lo_q, ev).value.value().to_u64(), UInt64(2))
    var hi_computes_before = db.key_compute_count(k_hi_q)
    var hi_checks_before = db.key_check_count(k_hi_q)
    var hi_in_checks_before = db.key_check_count(k_hi_in)
    var total_checks_before = db.stats.revalidate_check_count
    var skips_before = db.stats.skip_by_durability_count

    # Perform 5 consecutive LOW edits and re-fetch HIGH query after each.
    for i in range(5):
        _ = db.set_input_u64(k_lo_in, UInt64(10 + i), Durability.LOW)
        var hr = db.fetch(k_hi_q, ev)
        assert_true(hr.is_known())
        assert_equal(hr.value.value().to_u64(), UInt64(105))
        assert_equal(
            db.key_compute_count(k_hi_q),
            hi_computes_before,
            "HIGH query must not recompute on LOW edit",
        )
        assert_equal(
            db.key_check_count(k_hi_q),
            hi_checks_before,
            "HIGH query must not be checked on LOW edit",
        )
        assert_equal(
            db.key_check_count(k_hi_in),
            hi_in_checks_before,
            "HIGH input must not be checked on LOW edit",
        )
        assert_equal(
            db.stats.revalidate_check_count,
            total_checks_before,
            "LOW edit must produce zero dep checks for HIGH query",
        )

    assert_equal(db.stats.skip_by_durability_count, skips_before + UInt64(5))
    # Meanwhile LOW query does update cleanly.
    assert_equal(db.fetch(k_lo_q, ev).value.value().to_u64(), UInt64(15))

    # A HIGH edit DOES invalidate HIGH query.
    _ = db.set_input_u64(k_hi_in, UInt64(9), Durability.HIGH)
    assert_equal(db.fetch(k_hi_q, ev).value.value().to_u64(), UInt64(109))
    assert_equal(db.key_compute_count(k_hi_q), hi_computes_before + UInt64(1))


# ===-----------------------------------------------------------------------===#
# Test 3: Diamond dependency graph without redundant recomputation
# ===-----------------------------------------------------------------------===#


struct _DiamondEval(Copyable, Movable, QueryEvaluator):
    """Top -> {Left, Right} -> Leaf -> Input."""

    var k_in: QueryKey
    var k_leaf: QueryKey
    var k_left: QueryKey
    var k_right: QueryKey
    var k_top: QueryKey

    def __init__(
        out self,
        k_in: QueryKey,
        k_leaf: QueryKey,
        k_left: QueryKey,
        k_right: QueryKey,
        k_top: QueryKey,
    ):
        self.k_in = k_in
        self.k_leaf = k_leaf
        self.k_left = k_left
        self.k_right = k_right
        self.k_top = k_top

    def eval_query(
        mut self, mut db: QueryDb, key: QueryKey
    ) -> AnalysisResult[QueryPayload]:
        if key == self.k_leaf:
            var r = db.read_input(self.k_in)
            if not r.is_known():
                return AnalysisResult[QueryPayload].indeterminate(r.reason)
            return AnalysisResult[QueryPayload].known(
                QueryPayload.from_u64(r.value.value().to_u64() * UInt64(2))
            )
        if key == self.k_left:
            var r = db.fetch(self.k_leaf, self)
            if not r.is_known():
                return AnalysisResult[QueryPayload].indeterminate(r.reason)
            return AnalysisResult[QueryPayload].known(
                QueryPayload.from_u64(r.value.value().to_u64() + UInt64(3))
            )
        if key == self.k_right:
            var r = db.fetch(self.k_leaf, self)
            if not r.is_known():
                return AnalysisResult[QueryPayload].indeterminate(r.reason)
            return AnalysisResult[QueryPayload].known(
                QueryPayload.from_u64(r.value.value().to_u64() + UInt64(5))
            )
        if key == self.k_top:
            var l = db.fetch(self.k_left, self)
            if not l.is_known():
                return AnalysisResult[QueryPayload].indeterminate(l.reason)
            var r = db.fetch(self.k_right, self)
            if not r.is_known():
                return AnalysisResult[QueryPayload].indeterminate(r.reason)
            return AnalysisResult[QueryPayload].known(
                QueryPayload.from_u64(l.value.value().to_u64() + r.value.value().to_u64())
            )
        return AnalysisResult[QueryPayload].indeterminate(
            IndeterminateReason.UNSUPPORTED_OP
        )


def test_diamond_no_redundant_recompute() raises:
    var db = QueryDb()
    var k_in = QueryKey.make(QUERY_KIND_INPUT, 100)
    var k_leaf = QueryKey.make(QUERY_KIND_USER_BASE, 1)
    var k_left = QueryKey.make(QUERY_KIND_USER_BASE, 2)
    var k_right = QueryKey.make(QUERY_KIND_USER_BASE, 3)
    var k_top = QueryKey.make(QUERY_KIND_USER_BASE, 4)
    var ev = _DiamondEval(k_in, k_leaf, k_left, k_right, k_top)

    _ = db.set_input_u64(k_in, UInt64(10), Durability.MEDIUM)
    var r1 = db.fetch(k_top, ev)
    # leaf = 20, left = 23, right = 25, top = 48
    assert_equal(r1.value.value().to_u64(), UInt64(48))
    assert_equal(db.key_compute_count(k_leaf), UInt64(1))
    assert_equal(db.key_compute_count(k_left), UInt64(1))
    assert_equal(db.key_compute_count(k_right), UInt64(1))
    assert_equal(db.key_compute_count(k_top), UInt64(1))

    # Mutate input: leaf must STILL recompute exactly once, not twice!
    _ = db.set_input_u64(k_in, UInt64(20), Durability.MEDIUM)
    var r2 = db.fetch(k_top, ev)
    # leaf = 40, left = 43, right = 45, top = 88
    assert_equal(r2.value.value().to_u64(), UInt64(88))
    assert_equal(db.key_compute_count(k_leaf), UInt64(2))
    assert_equal(db.key_compute_count(k_left), UInt64(2))
    assert_equal(db.key_compute_count(k_right), UInt64(2))
    assert_equal(db.key_compute_count(k_top), UInt64(2))


# ===-----------------------------------------------------------------------===#
# Test 4: Cycle detection (error mode AND fixed-point convergence/divergence)
# ===-----------------------------------------------------------------------===#


struct _CycleEval(Copyable, Movable, QueryEvaluator):
    """Supports error cycle (A->B->A), converging fixed point, and diverging cycle."""

    var mode: Int  # 0=error/plain, 1=converge to 4, 2=oscillate 0<->1
    var k_a: QueryKey
    var k_b: QueryKey

    def __init__(out self, mode: Int, k_a: QueryKey, k_b: QueryKey):
        self.mode = mode
        self.k_a = k_a
        self.k_b = k_b

    def eval_query(
        mut self, mut db: QueryDb, key: QueryKey
    ) -> AnalysisResult[QueryPayload]:
        if key == self.k_a:
            var b = db.fetch(self.k_b, self)
            if not b.is_known():
                return AnalysisResult[QueryPayload].indeterminate(b.reason)
            var bv = b.value.value().to_u64()
            if self.mode == 1:
                var nv = bv + UInt64(1) if bv < UInt64(4) else UInt64(4)
                return AnalysisResult[QueryPayload].known(
                    QueryPayload.from_u64(nv)
                )
            if self.mode == 2:
                return AnalysisResult[QueryPayload].known(
                    QueryPayload.from_u64(UInt64(1) - bv)
                )
            return AnalysisResult[QueryPayload].known(
                QueryPayload.from_u64(bv + UInt64(1))
            )
        if key == self.k_b:
            var a = db.fetch(self.k_a, self)
            if not a.is_known():
                return AnalysisResult[QueryPayload].indeterminate(a.reason)
            return AnalysisResult[QueryPayload].known(
                QueryPayload.from_u64(a.value.value().to_u64())
            )
        return AnalysisResult[QueryPayload].indeterminate(
            IndeterminateReason.UNSUPPORTED_OP
        )


def test_cycle_error_and_fixed_point() raises:
    var k_a = QueryKey.make(QUERY_KIND_USER_BASE, 10)
    var k_b = QueryKey.make(QUERY_KIND_USER_BASE, 11)

    # 4a. Error mode.
    var db_err = QueryDb()
    var ev_err = _CycleEval(0, k_a, k_b)
    var r_err = db_err.fetch(k_a, ev_err)
    assert_true(r_err.is_indeterminate())
    assert_equal(r_err.reason, IndeterminateReason.CYCLE)
    assert_true(db_err.stats.cycle_count >= UInt64(1))
    assert_true("cyclic" in db_err.diagnostics.render_human())

    # 4b. Fixed-point convergence mode: 0 -> 1 -> 2 -> 3 -> 4 -> 4 (converges!).
    var db_fp = QueryDb()
    var ev_fp = _CycleEval(1, k_a, k_b)
    var r_fp = db_fp.fetch_fixed_point(
        k_a, QueryPayload.from_u64(UInt64(0)), UInt32(10), ev_fp
    )
    assert_true(r_fp.is_known())
    assert_equal(r_fp.value.value().to_u64(), UInt64(4))
    assert_equal(db_fp.stats.fixed_point_iters, UInt64(5))
    assert_equal(db_fp.stats.cycle_count, UInt64(0))
    # Subsequent call hits memo without re-iterating.
    var r_fp2 = db_fp.fetch_fixed_point(
        k_a, QueryPayload.from_u64(UInt64(0)), UInt32(10), ev_fp
    )
    assert_true(r_fp2.is_known())
    assert_equal(r_fp2.value.value().to_u64(), UInt64(4))
    assert_equal(db_fp.stats.fixed_point_iters, UInt64(5))

    # 4c. Non-convergent oscillation reports diagnostic + CYCLE.
    var db_div = QueryDb()
    var ev_div = _CycleEval(2, k_a, k_b)
    var r_div = db_div.fetch_fixed_point(
        k_a, QueryPayload.from_u64(UInt64(0)), UInt32(4), ev_div
    )
    assert_true(r_div.is_indeterminate())
    assert_equal(r_div.reason, IndeterminateReason.CYCLE)
    assert_equal(db_div.stats.cycle_count, UInt64(1))
    assert_true("did not converge" in db_div.diagnostics.render_human())


# ===-----------------------------------------------------------------------===#
# Test 5: Fuel exhaustion emits diagnostic + Indeterminate(FUEL_EXHAUSTED)
# ===-----------------------------------------------------------------------===#


struct _ChainEval(Copyable, Movable, QueryEvaluator):
    var base_in: QueryKey
    var depth_limit: UInt64

    def __init__(out self, base_in: QueryKey, depth_limit: UInt64):
        self.base_in = base_in
        self.depth_limit = depth_limit

    def eval_query(
        mut self, mut db: QueryDb, key: QueryKey
    ) -> AnalysisResult[QueryPayload]:
        if key.raw_id == UInt64(0):
            var v = db.read_input(self.base_in)
            if not v.is_known():
                return AnalysisResult[QueryPayload].indeterminate(v.reason)
            return AnalysisResult[QueryPayload].known(
                QueryPayload.from_u64(v.value.value().to_u64())
            )
        var prev = db.fetch(QueryKey.make(key.kind, key.raw_id - UInt64(1)), self)
        if not prev.is_known():
            return AnalysisResult[QueryPayload].indeterminate(prev.reason)
        return AnalysisResult[QueryPayload].known(
            QueryPayload.from_u64(prev.value.value().to_u64() + UInt64(1))
        )


def test_fuel_exhaustion() raises:
    var k_in = QueryKey.make(QUERY_KIND_INPUT, 999)
    # 5a. Step limit.
    var db_steps = QueryDb(
        fuel_config=FuelConfig(max_steps=UInt64(5), max_depth=UInt32(64), max_bytes=UInt64(1024))
    )
    _ = db_steps.set_input_u64(k_in, UInt64(1), Durability.LOW)
    var ev = _ChainEval(k_in, UInt64(20))
    var rs = db_steps.fetch(QueryKey.make(QUERY_KIND_USER_BASE, 10), ev)
    assert_true(rs.is_indeterminate())
    assert_equal(rs.reason, IndeterminateReason.FUEL_EXHAUSTED)
    assert_true(db_steps.stats.fuel_exhausted_count >= UInt64(1))
    assert_true(
        "evaluation limit exceeded" in db_steps.diagnostics.render_human()
    )

    # 5b. Depth limit.
    var db_depth = QueryDb(
        fuel_config=FuelConfig(max_steps=UInt64(100), max_depth=UInt32(3), max_bytes=UInt64(1024))
    )
    _ = db_depth.set_input_u64(k_in, UInt64(1), Durability.LOW)
    var rd = db_depth.fetch(QueryKey.make(QUERY_KIND_USER_BASE, 8), ev)
    assert_true(rd.is_indeterminate())
    assert_equal(rd.reason, IndeterminateReason.FUEL_EXHAUSTED)
    assert_true(
        "evaluation limit exceeded" in db_depth.diagnostics.render_human()
    )

    # 5c. Byte limit.
    var br = db_depth.fuel.alloc_bytes(UInt64(2048))
    assert_equal(br, IndeterminateReason.FUEL_EXHAUSTED)


# ===-----------------------------------------------------------------------===#
# Test 6: CancelToken aborts long query cleanly (entry + every 256 fuel steps)
# ===-----------------------------------------------------------------------===#


struct _LongEval(Copyable, Movable, QueryEvaluator):
    var cancel_at_step: UInt64
    var steps_done: UInt64

    def __init__(out self):
        self.cancel_at_step = 0
        self.steps_done = 0

    def eval_query(
        mut self, mut db: QueryDb, key: QueryKey
    ) -> AnalysisResult[QueryPayload]:
        for i in range(10000):
            self.steps_done += UInt64(1)
            if self.cancel_at_step > UInt64(0) and UInt64(i) == self.cancel_at_step:
                db.fuel.cancel_token.cancel()
            var r = db.fuel.consume(1)
            if r != IndeterminateReason.NONE:
                return AnalysisResult[QueryPayload].indeterminate(r)
        return AnalysisResult[QueryPayload].known(QueryPayload.from_u64(UInt64(42)))


def test_cancel_token_aborts() raises:
    # 6a. Pre-cancelled token stops immediately at query entry.
    var tok1 = CancelToken.new()
    tok1.cancel()
    var db1 = QueryDb(cancel_token=tok1)
    var ev1 = _LongEval()
    var r1 = db1.fetch(QueryKey.make(QUERY_KIND_USER_BASE, 1), ev1)
    assert_true(r1.is_indeterminate())
    assert_equal(r1.reason, IndeterminateReason.CANCELLED)
    assert_equal(ev1.steps_done, UInt64(0))

    # 6b. Mid-query cancellation trips at the next 256-step poll boundary.
    var tok2 = CancelToken.new()
    var db2 = QueryDb(cancel_token=tok2)
    var ev2 = _LongEval()
    ev2.cancel_at_step = UInt64(300)
    var r2 = db2.fetch(QueryKey.make(QUERY_KIND_USER_BASE, 2), ev2)
    assert_true(r2.is_indeterminate())
    assert_equal(r2.reason, IndeterminateReason.CANCELLED)
    assert_true(
        ev2.steps_done >= UInt64(300) and ev2.steps_done <= UInt64(515),
        "cancel must trip at the next 256-step boundary",
    )

    # 6c. Workspace revision bump cancels stale token cleanly.
    var tok_rev = CancelToken.new(UInt64(1))
    var child_tok = tok_rev.child_for_request()
    var db_rev = QueryDb(cancel_token=child_tok)
    _ = tok_rev.bump_rev()
    var ev_rev = _LongEval()
    var r_rev = db_rev.fetch(QueryKey.make(QUERY_KIND_USER_BASE, 3), ev_rev)
    assert_true(r_rev.is_indeterminate())
    assert_equal(r_rev.reason, IndeterminateReason.CANCELLED)
    assert_equal(ev_rev.steps_done, UInt64(0))

    # 6d. perno StopSource bridged via CancelToken.from_stop_token stops cleanly.
    def _stop_scenario(mut io: FiberIo[SimProactor]) raises -> Bool:
        var ss = StopSource()
        var tok3 = CancelToken.from_stop_token(ss.token())
        _ = ss.request_stop(io.worker())
        var db3 = QueryDb(cancel_token=tok3)
        var ev3 = _LongEval()
        var r3 = db3.fetch(QueryKey.make(QUERY_KIND_USER_BASE, 4), ev3)
        return (
            r3.is_indeterminate()
            and r3.reason == IndeterminateReason.CANCELLED
            and ev3.steps_done == UInt64(0)
        )

    var stop_sim = sim_run(_stop_scenario, seed=UInt64(0xCACE))
    assert_true(stop_sim.value)
    assert_true(stop_sim.zero_leaks)
    assert_equal(stop_sim.open_fds, 0)


# ===-----------------------------------------------------------------------===#
# Test 7: InFlightDedup under perno.sim_run (4 concurrent fibers, 1 compute)
# ===-----------------------------------------------------------------------===#


struct _SimQueryCompute(AsyncQueryCompute, Copyable, Movable):
    var fail_key: QueryKey
    var sleep_ms: Int

    def __init__(out self, fail_key: QueryKey, sleep_ms: Int):
        self.fail_key = fail_key
        self.sleep_ms = sleep_ms

    def compute[
        P: Proactor
    ](
        mut self, mut io: FiberIo[P], key: QueryKey
    ) raises IoError -> SendQueryPayload:
        if self.sleep_ms > 0:
            io.sleep(Duration.ms(self.sleep_ms))
        if key == self.fail_key:
            raise IoError.CANCELED
        return SendQueryPayload.from_payload(
            QueryPayload.from_u64(key.raw_id * UInt64(17))
        )


def test_inflight_dedup_sim() raises:
    def _scenario(mut io: FiberIo[SimProactor]) raises -> Int:
        var dedup = InFlightDedup()
        var dp = Pointer(to=dedup).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        var results = List[Optional[SendQueryPayload]](length=4, fill=None)
        var rp = Pointer(to=results).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var target = QueryKey.make(QUERY_KIND_SIGNATURE, 1001)
        var fail_k = QueryKey.make(QUERY_KIND_SIGNATURE, 2002)
        var grp = IoGroup[FiberIo[SimProactor]]()

        for i in range(4):
            var slot = i

            def _worker(
                mut wio: FiberIo[SimProactor],
                var args: Tuple[
                    MutPointer[InFlightDedup, MutUnsafeUntrackedOrigin],
                    MutPointer[
                        List[Optional[SendQueryPayload]],
                        MutUnsafeUntrackedOrigin,
                    ],
                    Int,
                    QueryKey,
                    QueryKey,
                ],
            ) raises:
                var w_dp = args[0]
                var w_rp = args[1]
                var w_slot = args[2]
                var w_key = args[3]
                var w_fail = args[4]
                if w_slot > 0:
                    wio.sleep(Duration.ms(1))
                var comp = _SimQueryCompute(w_fail, 10)
                w_rp[][w_slot] = Optional(w_dp[].run(wio, w_key, comp))

            grp.spawn(io, (dp, rp, slot, target, fail_k), _worker)

        grp^.wait_all_raising(io)
        _keep_alive(dp.unsafe_bitcast[NoneType]())
        _keep_alive(rp.unsafe_bitcast[NoneType]())

        assert_equal(dedup.compute_calls.load[ordering=.acquire](), 1)
        assert_equal(dedup.waiter_parks.load[ordering=.acquire](), 3)
        assert_equal(dedup.inflight_count(), 0)
        assert_equal(dedup.leader_tid, dedup.waiter_tid)

        var r0 = results[0].value().copy()
        assert_equal(r0.arc.get().to_u64(), UInt64(1001 * 17))
        for i in range(4):
            var ri = results[i].value().copy()
            assert_true(ri.arc is r0.arc)
            assert_equal(ri.value_hash, r0.value_hash)

        # Cached hit skips compute.
        var comp_hit = _SimQueryCompute(fail_k, 5)
        var r_hit = dedup.run(io, target, comp_hit)
        assert_true(r_hit.arc is r0.arc)
        assert_equal(dedup.compute_calls.load[ordering=.acquire](), 1)
        assert_equal(dedup.cache_hits.load[ordering=.acquire](), 1)

        # Leader failure propagates IoError.CANCELED to parked waiter.
        var leader_canceled = False
        var waiter_canceled = False
        var lc_p = Pointer(to=leader_canceled).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var wc_p = Pointer(to=waiter_canceled).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var grp2 = IoGroup[FiberIo[SimProactor]]()

        def _leader(
            mut wio: FiberIo[SimProactor],
        ) raises {imm dp, imm fail_k, imm lc_p}:
            var comp_f = _SimQueryCompute(fail_k, 10)
            try:
                _ = dp[].run(wio, fail_k, comp_f)
            except err:
                lc_p[] = err == IoError.CANCELED

        def _waiter(
            mut wio: FiberIo[SimProactor],
        ) raises {imm dp, imm fail_k, imm wc_p}:
            wio.sleep(Duration.ms(1))
            var comp_w = _SimQueryCompute(fail_k, 10)
            try:
                _ = dp[].run(wio, fail_k, comp_w)
            except err:
                wc_p[] = err == IoError.CANCELED

        grp2.spawn(io, _leader)
        grp2.spawn(io, _waiter)
        grp2^.wait_all_raising(io)
        _keep_alive(lc_p.unsafe_bitcast[NoneType]())
        _keep_alive(wc_p.unsafe_bitcast[NoneType]())

        assert_true(leader_canceled)
        assert_true(waiter_canceled)
        assert_equal(dedup.inflight_count(), 0)
        return dedup.compute_calls.load[ordering=.acquire]()

    var sim = sim_run(_scenario, seed=UInt64(0xD804))
    assert_equal(sim.value, 2)
    assert_true(sim.zero_leaks)
    assert_equal(sim.open_fds, 0)


# ===-----------------------------------------------------------------------===#
# Test 8: LRU eviction bounds memory, keeps HIGH, recomputes evicted entries
# ===-----------------------------------------------------------------------===#


struct _LruEval(Copyable, Movable, QueryEvaluator):
    var k_hi_in: QueryKey
    var k_lo_in: QueryKey

    def __init__(out self, k_hi_in: QueryKey, k_lo_in: QueryKey):
        self.k_hi_in = k_hi_in
        self.k_lo_in = k_lo_in

    def eval_query(
        mut self, mut db: QueryDb, key: QueryKey
    ) -> AnalysisResult[QueryPayload]:
        var inp = self.k_hi_in if key.kind == QUERY_KIND_ITEM_TREE else self.k_lo_in
        var r = db.read_input(inp)
        if not r.is_known():
            return AnalysisResult[QueryPayload].indeterminate(r.reason)
        return AnalysisResult[QueryPayload].known(
            QueryPayload.from_u64(
                r.value.value().to_u64() + key.raw_id, reported_bytes=UInt64(100)
            )
        )


def test_lru_eviction() raises:
    var db = QueryDb()
    var k_hi_in = QueryKey.make(QUERY_KIND_INPUT, 1)
    var k_lo_in = QueryKey.make(QUERY_KIND_INPUT, 2)
    _ = db.set_input_u64(k_hi_in, UInt64(10), Durability.HIGH)
    _ = db.set_input_u64(k_lo_in, UInt64(20), Durability.LOW)
    var ev = _LruEval(k_hi_in, k_lo_in)

    var k_hi = QueryKey.make(QUERY_KIND_ITEM_TREE, 1)
    var k_lo1 = QueryKey.make(QUERY_KIND_CHECK_BODY, 1)
    var k_lo2 = QueryKey.make(QUERY_KIND_CHECK_BODY, 2)
    var k_lo3 = QueryKey.make(QUERY_KIND_CHECK_BODY, 3)

    _ = db.fetch(k_hi, ev)   # 100 B, HIGH (oldest overall, must be kept!)
    _ = db.fetch(k_lo1, ev)  # 100 B, LOW (coldest LOW -> evict first)
    _ = db.fetch(k_lo2, ev)  # 100 B, LOW
    _ = db.fetch(k_lo3, ev)  # 100 B, LOW
    assert_equal(db.total_memo_bytes, UInt64(400))

    # Touch k_lo1 so k_lo2 becomes coldest LOW!
    _ = db.fetch(k_lo1, ev)

    var evicted = db.evict_lru(UInt64(200), Durability.HIGH)
    assert_equal(evicted, 2)
    assert_equal(db.total_memo_bytes, UInt64(200))
    assert_true(k_hi in db.memos, "HIGH query must be retained")
    assert_true(k_lo1 in db.memos, "hot LOW query must be retained")
    assert_false(k_lo2 in db.memos, "coldest LOW query must be evicted")
    assert_false(k_lo3 in db.memos, "second-coldest LOW query must be evicted")

    # Evicted entry recomputes transparently on next fetch.
    var r2 = db.fetch(k_lo2, ev)
    assert_true(r2.is_known())
    assert_equal(r2.value.value().to_u64(), UInt64(22))
    assert_equal(db.key_compute_count(k_lo2), UInt64(2))
    assert_equal(db.key_compute_count(k_hi), UInt64(1))


# ===-----------------------------------------------------------------------===#
# Test 9: debug_reverify passes valid DAG and catches missing dependency edge
# ===-----------------------------------------------------------------------===#


struct _BuggyDepEval(Copyable, Movable, QueryEvaluator):
    var k_a: QueryKey
    var k_b: QueryKey
    var k_good: QueryKey
    var k_bad: QueryKey
    var omit_b_dep: Bool

    def __init__(
        out self,
        k_a: QueryKey,
        k_b: QueryKey,
        k_good: QueryKey,
        k_bad: QueryKey,
        omit_b_dep: Bool,
    ):
        self.k_a = k_a
        self.k_b = k_b
        self.k_good = k_good
        self.k_bad = k_bad
        self.omit_b_dep = omit_b_dep

    def eval_query(
        mut self, mut db: QueryDb, key: QueryKey
    ) -> AnalysisResult[QueryPayload]:
        var a = db.read_input(self.k_a)
        if not a.is_known():
            return AnalysisResult[QueryPayload].indeterminate(a.reason)
        if key == self.k_good:
            var b = db.read_input(self.k_b)
            if not b.is_known():
                return AnalysisResult[QueryPayload].indeterminate(b.reason)
            return AnalysisResult[QueryPayload].known(
                QueryPayload.from_u64(a.value.value().to_u64() + b.value.value().to_u64())
            )
        if key == self.k_bad:
            if self.omit_b_dep:
                # Intentionally untracked read simulating a missing dependency edge!
                var b_untracked = db.peek_input_untracked(self.k_b)
                if not b_untracked:
                    return AnalysisResult[QueryPayload].indeterminate(
                        IndeterminateReason.UNRESOLVED_IMPORT
                    )
                return AnalysisResult[QueryPayload].known(
                    QueryPayload.from_u64(
                        a.value.value().to_u64() + b_untracked.value().to_u64()
                    )
                )
            var b = db.read_input(self.k_b)
            if not b.is_known():
                return AnalysisResult[QueryPayload].indeterminate(b.reason)
            return AnalysisResult[QueryPayload].known(
                QueryPayload.from_u64(a.value.value().to_u64() + b.value.value().to_u64())
            )
        return AnalysisResult[QueryPayload].indeterminate(
            IndeterminateReason.UNSUPPORTED_OP
        )


def test_debug_reverify_catches_missing_edge() raises:
    var k_a = QueryKey.make(QUERY_KIND_INPUT, 1)
    var k_b = QueryKey.make(QUERY_KIND_INPUT, 2)
    var k_good = QueryKey.make(QUERY_KIND_USER_BASE, 1)
    var k_bad = QueryKey.make(QUERY_KIND_USER_BASE, 2)

    # 9a. Valid DAG passes before and after edit.
    var db_ok = QueryDb(debug_reverify=True)
    _ = db_ok.set_input_u64(k_a, UInt64(1), Durability.LOW)
    _ = db_ok.set_input_u64(k_b, UInt64(10), Durability.LOW)
    var ev_ok = _BuggyDepEval(k_a, k_b, k_good, k_bad, omit_b_dep=False)
    assert_equal(db_ok.fetch(k_good, ev_ok).value.value().to_u64(), UInt64(11))
    _ = db_ok.set_input_u64(k_b, UInt64(20), Durability.LOW)
    assert_equal(db_ok.fetch(k_good, ev_ok).value.value().to_u64(), UInt64(21))
    var rep_ok = db_ok.commit_revision_and_verify(ev_ok)
    assert_true(rep_ok.ok)
    assert_equal(rep_ok.checked, 1)

    # 9b. Omitted dependency edge is caught by debug_reverify!
    var db_bad = QueryDb(debug_reverify=True)
    _ = db_bad.set_input_u64(k_a, UInt64(1), Durability.LOW)
    _ = db_bad.set_input_u64(k_b, UInt64(10), Durability.LOW)
    var ev_bad = _BuggyDepEval(k_a, k_b, k_good, k_bad, omit_b_dep=True)
    assert_equal(db_bad.fetch(k_bad, ev_bad).value.value().to_u64(), UInt64(11))
    # Mutate untracked B -> memo erroneously stays at 11!
    _ = db_bad.set_input_u64(k_b, UInt64(99), Durability.LOW)
    assert_equal(db_bad.fetch(k_bad, ev_bad).value.value().to_u64(), UInt64(11))

    var rep_bad = db_bad.reverify_all(ev_bad)
    assert_false(rep_bad.ok)
    assert_equal(len(rep_bad.mismatched_keys), 1)
    assert_equal(rep_bad.mismatched_keys[0], k_bad)
    var raised = False
    try:
        db_bad.verify_or_raise(ev_bad)
    except:
        raised = True
    assert_true(raised, "verify_or_raise must fail on missing dep edge")


# ===-----------------------------------------------------------------------===#
# Test 10: disk_cache round-trip, dep-fingerprint mismatch, corruption reject
# ===-----------------------------------------------------------------------===#


def test_disk_cache() raises:
    var root = String("/tmp/mo_v4_test_query_db_disk_cache")
    var cache = DiskCache(
        root_dir=root, schema_version=UInt32(1), toolchain_id=UInt64(0x1300)
    )
    var content_h = ValueHash.from_string("def foo() -> Int: return 1")
    var d1 = ValueHash.from_u64(UInt64(11))
    var d2 = ValueHash.from_u64(UInt64(22))
    var dep_list = List[ValueHash]()
    dep_list.append(d1)
    dep_list.append(d2)
    var dep_fp = compute_dep_fingerprint(dep_list)

    var payload_str = String("summary:foo()->Int")
    var payload = payload_str.as_bytes()
    var key = cache.make_key(QUERY_KIND_ITEM_TREE, content_h, dep_fp)

    # Miss before store.
    assert_equal(cache.load_checked(key).status, DiskCacheStatus.miss)

    # Atomic store + round-trip load.
    cache.store(key, payload)
    var loaded = cache.load_checked(key)
    assert_true(loaded.is_hit())
    assert_equal(len(loaded.payload), len(payload))
    for i in range(len(payload)):
        assert_equal(loaded.payload[i], payload[i])

    # Dep-fingerprint mismatch returns miss on key path and mismatch_deps on explicit path!
    var dep_list_other = List[ValueHash]()
    dep_list_other.append(d1)
    dep_list_other.append(ValueHash.from_u64(UInt64(99)))
    var dep_fp_other = compute_dep_fingerprint(dep_list_other)
    var key_other_dep = cache.make_key(
        QUERY_KIND_ITEM_TREE, content_h, dep_fp_other
    )
    assert_equal(cache.load_checked(key_other_dep).status, DiskCacheStatus.miss)
    assert_equal(
        cache.load_checked_at_path(cache.entry_path(key), key_other_dep).status,
        DiskCacheStatus.mismatch_deps,
    )

    # Schema/toolchain/content/kind mismatches rejected cleanly.
    var key_bad_schema = CacheKey(
        UInt32(2), UInt64(0x1300), content_h, dep_fp, QUERY_KIND_ITEM_TREE
    )
    assert_equal(
        cache.load_checked_at_path(cache.entry_path(key), key_bad_schema).status,
        DiskCacheStatus.mismatch_schema,
    )
    var key_bad_tc = CacheKey(
        UInt32(1), UInt64(0x1400), content_h, dep_fp, QUERY_KIND_ITEM_TREE
    )
    assert_equal(
        cache.load_checked_at_path(cache.entry_path(key), key_bad_tc).status,
        DiskCacheStatus.mismatch_toolchain,
    )

    # Corrupt file rejection: truncated, bad magic, flipped payload byte.
    var corrupt_path = root + "/corrupt.moqc"
    with open(corrupt_path, "w") as fh:
        fh.write("short")
    assert_equal(
        cache.load_checked_at_path(corrupt_path, key).status,
        DiskCacheStatus.corrupt_size,
    )

    var frame = cache.encode_frame(key, payload)
    var bad_magic = frame.copy()
    bad_magic[0] = UInt8(ord("X"))
    var bad_magic_path = root + "/bad_magic.moqc"
    with open(bad_magic_path, "w") as fh:
        fh.write_bytes(Span(bad_magic))
    assert_equal(
        cache.load_checked_at_path(bad_magic_path, key).status,
        DiskCacheStatus.corrupt_magic,
    )

    var bad_chk = frame.copy()
    bad_chk[len(bad_chk) - 1] ^= UInt8(0x01)
    var bad_chk_path = root + "/bad_chk.moqc"
    with open(bad_chk_path, "w") as fh:
        fh.write_bytes(Span(bad_chk))
    assert_equal(
        cache.load_checked_at_path(bad_chk_path, key).status,
        DiskCacheStatus.corrupt_checksum,
    )
    assert_false(Bool(cache.load(key_other_dep)))

    _ = cache.delete_entry(key)


def main() raises:
    var filter = String("")
    var args = argv()
    if len(args) > 1:
        filter = String(args[1])

    var runner = TestRunner("mo_v4.query_db", filter)
    runner.run("body_edit_early_cutoff", test_body_edit_early_cutoff)
    runner.run("low_edit_skips_high_queries", test_low_edit_skips_high_queries)
    runner.run("diamond_no_redundant_recompute", test_diamond_no_redundant_recompute)
    runner.run("cycle_error_and_fixed_point", test_cycle_error_and_fixed_point)
    runner.run("fuel_exhaustion", test_fuel_exhaustion)
    runner.run("cancel_token_aborts", test_cancel_token_aborts)
    runner.run("inflight_dedup_sim", test_inflight_dedup_sim)
    runner.run("lru_eviction", test_lru_eviction)
    runner.run(
        "debug_reverify_catches_missing_edge",
        test_debug_reverify_catches_missing_edge,
    )
    runner.run("disk_cache", test_disk_cache)
    runner.finish()
