"""Salsa-style demand-driven incremental query engine for `mo_v4`.

Features:
- Three-tier `Durability` (`LOW`, `MEDIUM`, `HIGH`) with per-durability
  `last_changed_at[3]` timestamps so `LOW` edits skip `HIGH` revalidation.
- Red/green `maybe_changed_after` revalidation with early cutoff on equal
  128-bit `ValueHash`.
- Automatic dependency edge recording via the active query stack.
- Re-entrant cycle detection in both `ERROR` mode and `FIXED_POINT` iteration
  mode (with caller-supplied initial value and non-convergence diagnostic).
- Explicit `FuelConfig` / `FuelCounter` (checks `CancelToken` every 256 steps;
  emits `"evaluation limit exceeded"` diagnostic on exhaustion).
- Cooperative `CancelToken` checks at every query entry and every 256 fuel steps.
- Fiber-parked single-flight `InFlightDedup` backed by `perno` `OneshotChannel`
  and `SpinLock` (ported from S0 spike; 0 OS threads blocked).
- Byte-bounded LRU eviction preserving `min_durability_keep` (default `HIGH`).
- `debug_reverify` mode recomputing all cached queries from scratch to catch
  missing dependency edges.
"""

from std.atomic import Atomic
from std.collections import Array, Dict, List, Optional

from mo_v4.base.diag import (
    DiagNote,
    Diagnostic,
    DiagnosticEngine,
    Severity,
    TextSpan,
)
from mo_v4.base.hash import hash128
from mo_v4.base.ids import DiagId
from mo_v4.base.result import AnalysisResult, IndeterminateReason
from mo_v4.base.sync import CancelToken, FrozenArc
from perno import FiberIo, IoError, oneshot_channel
from perno.spi import (
    OneshotSender,
    Proactor,
    Send,
    SpinLock,
    Sync,
)
from perno.sys.thread import pthread_self


# ===-----------------------------------------------------------------------===#
# Durability & Well-Known Query Kinds
# ===-----------------------------------------------------------------------===#

comptime DURABILITY_LOW: UInt8 = 0
comptime DURABILITY_MEDIUM: UInt8 = 1
comptime DURABILITY_HIGH: UInt8 = 2
comptime DURABILITY_COUNT: Int = 3

comptime QUERY_KIND_INPUT: UInt16 = 0
comptime QUERY_KIND_ITEM_TREE: UInt16 = 1
comptime QUERY_KIND_SIGNATURE: UInt16 = 2
comptime QUERY_KIND_CHECK_BODY: UInt16 = 3
comptime QUERY_KIND_LIFETIMES: UInt16 = 4
comptime QUERY_KIND_USER_BASE: UInt16 = 100

comptime CANCEL_CHECK_INTERVAL: UInt64 = 256


@fieldwise_init
struct Durability(Equatable, Hashable, TrivialRegisterPassable, Writable):
    """Volatility tier controlling Salsa revalidation skipping.

    - `LOW` (0): open editor buffers (edited frequently).
    - `MEDIUM` (1): closed workspace files.
    - `HIGH` (2): Base/stdlib/`.mojoc` inputs (rarely change).
    """

    var value: UInt8

    comptime LOW = Self(DURABILITY_LOW)
    comptime MEDIUM = Self(DURABILITY_MEDIUM)
    comptime HIGH = Self(DURABILITY_HIGH)

    @inline(.always)
    def to_index(self) -> Int:
        if self.value >= UInt8(DURABILITY_COUNT):
            return DURABILITY_COUNT - 1
        return Int(self.value)

    @staticmethod
    @inline(.always)
    def from_raw(raw: UInt8) -> Self:
        if raw >= UInt8(DURABILITY_COUNT):
            return Self.HIGH
        return Self(raw)

    @staticmethod
    @inline(.always)
    def min_of(a: Self, b: Self) -> Self:
        if a.value <= b.value:
            return a
        return b

    @staticmethod
    @inline(.always)
    def max_of(a: Self, b: Self) -> Self:
        if a.value >= b.value:
            return a
        return b

    @inline(.always)
    def __lt__(self, rhs: Self) -> Bool:
        return self.value < rhs.value

    @inline(.always)
    def __le__(self, rhs: Self) -> Bool:
        return self.value <= rhs.value

    @inline(.always)
    def __gt__(self, rhs: Self) -> Bool:
        return self.value > rhs.value

    @inline(.always)
    def __ge__(self, rhs: Self) -> Bool:
        return self.value >= rhs.value


# ===-----------------------------------------------------------------------===#
# QueryKey & ValueHash
# ===-----------------------------------------------------------------------===#


@fieldwise_init
struct QueryKey(Equatable, Hashable, TrivialRegisterPassable, Writable):
    """Stable identifier for an input slot or derived query memo entry."""

    var kind: UInt16
    var raw_id: UInt64
    var sub_id: UInt64

    @staticmethod
    @inline(.always)
    def make(kind: UInt16, raw_id: UInt64, sub_id: UInt64 = 0) -> Self:
        return Self(kind, raw_id, sub_id)

    @inline(.always)
    def less_than(self, rhs: Self) -> Bool:
        if self.kind != rhs.kind:
            return self.kind < rhs.kind
        if self.raw_id != rhs.raw_id:
            return self.raw_id < rhs.raw_id
        return self.sub_id < rhs.sub_id


@inline(.always)
def _splitmix64(var x: UInt64) -> UInt64:
    x += UInt64(0x9E37_79B9_7F4A_7C15)
    x = (x ^ (x >> UInt64(30))) * UInt64(0xBF58_476D_1CE4_E5B9)
    x = (x ^ (x >> UInt64(27))) * UInt64(0x94D0_49BB_1331_11EB)
    return x ^ (x >> UInt64(31))


@fieldwise_init
struct ValueHash(Equatable, Hashable, TrivialRegisterPassable, Writable):
    """Deterministic 128-bit content/value digest for early cutoff."""

    var lo: UInt64
    var hi: UInt64

    comptime ZERO = Self(0, 0)

    @staticmethod
    def from_pair(lo: UInt64, hi: UInt64) -> Self:
        return Self(lo, hi)

    @staticmethod
    def from_bytes(bytes: Span[UInt8, _]) -> Self:
        var pair = hash128(bytes)
        return Self(pair[0], pair[1])

    @staticmethod
    def from_u64(v: UInt64) -> Self:
        return Self(_splitmix64(v), _splitmix64(v ^ UInt64(0xD6E8_FEB8_6659_FD93)))

    @staticmethod
    def from_string(s: String) -> Self:
        return Self.from_bytes(s.as_bytes())

    @inline(.always)
    def mix(self, other: Self) -> Self:
        var nlo = _splitmix64(
            self.lo ^ (other.lo * UInt64(0x9E37_79B1_85EB_CA87))
        )
        var nhi = _splitmix64(
            self.hi ^ (other.hi * UInt64(0xC2B2_AE3D_27D4_EB4F)) ^ nlo
        )
        return Self(nlo, nhi)


# ===-----------------------------------------------------------------------===#
# Revision
# ===-----------------------------------------------------------------------===#


struct Revision(Copyable, Equatable, Movable, Writable):
    """Monotonic database revision tracking per-durability change watermarks.

    When a `durability` input mutates to new revision `r`, `last_changed_at[d]`
    advances to `r` for all `d <= durability`. Queries at higher durability
    skip revalidation entirely whenever `last_changed_at[q.durability] <=
    q.verified_at`.
    """

    var value: UInt64
    var last_changed_at: Array[UInt64, 3]

    def __init__(out self, value: UInt64 = 1):
        self.value = value
        self.last_changed_at = Array[UInt64, 3](fill=value)

    def bump(mut self, durability: Durability) -> UInt64:
        self.value += UInt64(1)
        var top = durability.to_index()
        for i in range(top + 1):
            self.last_changed_at[i] = self.value
        return self.value

    @inline(.always)
    def last_changed_for(self, durability: Durability) -> UInt64:
        return self.last_changed_at[durability.to_index()]

    @inline(.always)
    def can_skip_revalidation(
        self, durability: Durability, verified_at: UInt64
    ) -> Bool:
        return self.last_changed_at[durability.to_index()] <= verified_at

    def __eq__(self, rhs: Self) -> Bool:
        if self.value != rhs.value:
            return False
        return (
            self.last_changed_at[0] == rhs.last_changed_at[0]
            and self.last_changed_at[1] == rhs.last_changed_at[1]
            and self.last_changed_at[2] == rhs.last_changed_at[2]
        )

    def write_to[W: Writer](self, mut writer: W):
        writer.write(
            "Revision(",
            self.value,
            ", [",
            self.last_changed_at[0],
            ", ",
            self.last_changed_at[1],
            ", ",
            self.last_changed_at[2],
            "])",
        )


# ===-----------------------------------------------------------------------===#
# FuelConfig & FuelCounter
# ===-----------------------------------------------------------------------===#


@fieldwise_init
struct FuelConfig(Equatable, TrivialRegisterPassable, Writable):
    """Explicit evaluation budgets (exhaustion emits diagnostics, never silent caps)."""

    var max_steps: UInt64
    var max_depth: UInt32
    var max_bytes: UInt64

    @staticmethod
    def default() -> Self:
        return Self(
            max_steps=UInt64(100_000),
            max_depth=UInt32(128),
            max_bytes=UInt64(64 * 1024 * 1024),
        )

    @staticmethod
    def unlimited() -> Self:
        return Self(
            max_steps=UInt64.max,
            max_depth=UInt32.max,
            max_bytes=UInt64.max,
        )


struct FuelCounter(Copyable, Movable):
    """Tracks steps, recursion depth, bytes, and periodic `CancelToken` polling."""

    var config: FuelConfig
    var steps: UInt64
    var depth: UInt32
    var bytes_used: UInt64
    var cancel_token: CancelToken
    var exhausted: Bool
    var cancelled: Bool
    var failure_reason: IndeterminateReason
    var diagnostic_msg: String
    var cancel_checks: UInt64

    def __init__(
        out self,
        config: FuelConfig = FuelConfig.default(),
        cancel_token: CancelToken = CancelToken.none(),
    ):
        self.config = config
        self.steps = 0
        self.depth = 0
        self.bytes_used = 0
        self.cancel_token = cancel_token.copy()
        self.exhausted = False
        self.cancelled = False
        self.failure_reason = IndeterminateReason.NONE
        self.diagnostic_msg = String("")
        self.cancel_checks = 0

    def reset(mut self):
        self.steps = 0
        self.depth = 0
        self.bytes_used = 0
        self.exhausted = False
        self.cancelled = False
        self.failure_reason = IndeterminateReason.NONE
        self.diagnostic_msg = String("")
        self.cancel_checks = 0

    def set_cancel_token(mut self, token: CancelToken):
        self.cancel_token = token.copy()

    def _trip_cancel(mut self) -> IndeterminateReason:
        self.cancelled = True
        self.failure_reason = IndeterminateReason.CANCELLED
        self.diagnostic_msg = String("query cancelled")
        return IndeterminateReason.CANCELLED

    def _trip_exhausted(mut self, msg: String) -> IndeterminateReason:
        self.exhausted = True
        self.failure_reason = IndeterminateReason.FUEL_EXHAUSTED
        self.diagnostic_msg = msg
        return IndeterminateReason.FUEL_EXHAUSTED

    @inline(.always)
    def check_cancel(mut self) -> IndeterminateReason:
        if self.cancelled:
            return IndeterminateReason.CANCELLED
        self.cancel_checks += UInt64(1)
        if self.cancel_token.is_cancelled():
            return self._trip_cancel()
        return IndeterminateReason.NONE

    def consume(mut self, cost: UInt64 = 1) -> IndeterminateReason:
        if self.cancelled:
            return IndeterminateReason.CANCELLED
        if self.exhausted:
            return IndeterminateReason.FUEL_EXHAUSTED

        var prev = self.steps
        var next_steps: UInt64
        if UInt64.max - prev < cost:
            next_steps = UInt64.max
        else:
            next_steps = prev + cost
        self.steps = next_steps

        # Poll CancelToken every 256 fuel steps.
        if (prev // CANCEL_CHECK_INTERVAL) != (
            next_steps // CANCEL_CHECK_INTERVAL
        ):
            var cr = self.check_cancel()
            if cr != IndeterminateReason.NONE:
                return cr

        if self.steps > self.config.max_steps:
            return self._trip_exhausted(
                String("evaluation limit exceeded: step budget exhausted")
            )
        return IndeterminateReason.NONE

    def enter_depth(mut self) -> IndeterminateReason:
        if self.cancelled:
            return IndeterminateReason.CANCELLED
        if self.exhausted:
            return IndeterminateReason.FUEL_EXHAUSTED
        if self.depth == UInt32.max:
            return self._trip_exhausted(
                String("evaluation limit exceeded: recursion depth exhausted")
            )
        self.depth += UInt32(1)
        if self.depth > self.config.max_depth:
            return self._trip_exhausted(
                String("evaluation limit exceeded: max recursion depth exceeded")
            )
        return IndeterminateReason.NONE

    def leave_depth(mut self):
        if self.depth > UInt32(0):
            self.depth -= UInt32(1)

    def alloc_bytes(mut self, n: UInt64) -> IndeterminateReason:
        if self.cancelled:
            return IndeterminateReason.CANCELLED
        if self.exhausted:
            return IndeterminateReason.FUEL_EXHAUSTED
        if UInt64.max - self.bytes_used < n:
            self.bytes_used = UInt64.max
            return self._trip_exhausted(
                String("evaluation limit exceeded: byte budget exhausted")
            )
        self.bytes_used += n
        if self.bytes_used > self.config.max_bytes:
            return self._trip_exhausted(
                String("evaluation limit exceeded: max bytes exceeded")
            )
        return IndeterminateReason.NONE


# ===-----------------------------------------------------------------------===#
# Payload & Memo Types
# ===-----------------------------------------------------------------------===#


def _append_u64_le(mut out: List[UInt8], v: UInt64):
    for i in range(8):
        out.append(UInt8((v >> UInt64(i * 8)) & UInt64(0xFF)))


def _read_u64_le(bytes: Span[UInt8, _], offset: Int) -> UInt64:
    var v: UInt64 = 0
    for i in range(8):
        v |= UInt64(bytes[offset + i]) << UInt64(i * 8)
    return v


struct QueryPayload(Copyable, Deinitable, Movable):
    """Immutable-friendly byte-serialized query output stored in `FrozenArc`."""

    var bytes: List[UInt8]
    var tag: UInt32
    var reported_bytes: UInt64

    def __init__(out self):
        self.bytes = List[UInt8]()
        self.tag = 0
        self.reported_bytes = 0

    def __init__(
        out self,
        var bytes: List[UInt8],
        tag: UInt32 = 0,
        reported_bytes: UInt64 = 0,
    ):
        self.bytes = bytes^
        self.tag = tag
        self.reported_bytes = reported_bytes

    @staticmethod
    def empty(tag: UInt32 = 0) -> Self:
        return Self(List[UInt8](), tag=tag, reported_bytes=0)

    @staticmethod
    def from_bytes(
        data: Span[UInt8, _], tag: UInt32 = 0, reported_bytes: UInt64 = 0
    ) -> Self:
        var buf = List[UInt8](capacity=len(data))
        for i in range(len(data)):
            buf.append(data[i])
        return Self(buf^, tag=tag, reported_bytes=reported_bytes)

    @staticmethod
    def from_u64(
        v: UInt64, tag: UInt32 = 0, reported_bytes: UInt64 = 0
    ) -> Self:
        var buf = List[UInt8](capacity=8)
        _append_u64_le(buf, v)
        return Self(buf^, tag=tag, reported_bytes=reported_bytes)

    @staticmethod
    def from_string(
        s: String, tag: UInt32 = 0, reported_bytes: UInt64 = 0
    ) -> Self:
        return Self.from_bytes(
            s.as_bytes(), tag=tag, reported_bytes=reported_bytes
        )

    def to_u64(self) -> UInt64:
        if len(self.bytes) < 8:
            return UInt64(0)
        return _read_u64_le(self.bytes, 0)

    def to_string(self) -> String:
        if len(self.bytes) == 0:
            return String("")
        var copy_bytes = List[UInt8](capacity=len(self.bytes))
        for i in range(len(self.bytes)):
            copy_bytes.append(self.bytes[i])
        return String(unsafe_from_utf8=copy_bytes)

    def byte_size(self) -> UInt64:
        return UInt64(len(self.bytes))

    def effective_bytes(self) -> UInt64:
        if self.reported_bytes > UInt64(0):
            return self.reported_bytes
        return UInt64(len(self.bytes))

    def content_hash(self) -> ValueHash:
        var h = ValueHash.from_bytes(self.bytes)
        if self.tag != UInt32(0):
            return h.mix(ValueHash.from_u64(UInt64(self.tag)))
        return h

    def equals_payload(self, rhs: Self) -> Bool:
        if self.tag != rhs.tag or len(self.bytes) != len(rhs.bytes):
            return False
        for i in range(len(self.bytes)):
            if self.bytes[i] != rhs.bytes[i]:
                return False
        return True


struct PayloadHandle(Copyable, Deinitable, Movable):
    """Cheap ref-counted handle returned from `QueryDb` lookups."""

    var arc: FrozenArc[QueryPayload]
    var value_hash: ValueHash
    var changed_at: UInt64
    var verified_at: UInt64
    var durability: Durability
    var arena_bytes: UInt64

    def __init__(
        out self,
        arc: FrozenArc[QueryPayload],
        value_hash: ValueHash,
        changed_at: UInt64,
        verified_at: UInt64,
        durability: Durability,
        arena_bytes: UInt64,
    ):
        self.arc = arc
        self.value_hash = value_hash
        self.changed_at = changed_at
        self.verified_at = verified_at
        self.durability = durability
        self.arena_bytes = arena_bytes

    def to_u64(self) -> UInt64:
        return self.arc.get().to_u64()

    def to_string(self) -> String:
        return self.arc.get().to_string()


struct SendQueryPayload(Copyable, Deinitable, Movable, Send, Sync):
    """Bridges `FrozenArc[QueryPayload]` to `perno.spi.{Send,Sync}` channels."""

    var arc: FrozenArc[QueryPayload]
    var value_hash: ValueHash

    def __init__(out self, arc: FrozenArc[QueryPayload], value_hash: ValueHash):
        self.arc = arc
        self.value_hash = value_hash

    @staticmethod
    def from_payload(var payload: QueryPayload) -> Self:
        var h = payload.content_hash()
        return Self(FrozenArc[QueryPayload](payload^), h)


struct MemoEntry(Copyable, Movable):
    """Cached result metadata and dependency edges for one derived query."""

    var key: QueryKey
    var payload: FrozenArc[QueryPayload]
    var value_hash: ValueHash
    var verified_at: UInt64
    var changed_at: UInt64
    var durability: Durability
    var deps: List[QueryKey]
    var arena_bytes: UInt64
    var lru_tick: UInt64

    def __init__(
        out self,
        key: QueryKey,
        payload: FrozenArc[QueryPayload],
        value_hash: ValueHash,
        verified_at: UInt64,
        changed_at: UInt64,
        durability: Durability,
        var deps: List[QueryKey],
        arena_bytes: UInt64,
        lru_tick: UInt64,
    ):
        self.key = key
        self.payload = payload
        self.value_hash = value_hash
        self.verified_at = verified_at
        self.changed_at = changed_at
        self.durability = durability
        self.deps = deps^
        self.arena_bytes = arena_bytes
        self.lru_tick = lru_tick

    def to_handle(self) -> PayloadHandle:
        return PayloadHandle(
            self.payload,
            self.value_hash,
            self.changed_at,
            self.verified_at,
            self.durability,
            self.arena_bytes,
        )


struct InputSlot(Copyable, Movable):
    """Leaf input entry storing content digest, durability, and revision."""

    var key: QueryKey
    var content_hash: ValueHash
    var payload: FrozenArc[QueryPayload]
    var changed_at: UInt64
    var durability: Durability

    def __init__(
        out self,
        key: QueryKey,
        content_hash: ValueHash,
        payload: FrozenArc[QueryPayload],
        changed_at: UInt64,
        durability: Durability,
    ):
        self.key = key
        self.content_hash = content_hash
        self.payload = payload
        self.changed_at = changed_at
        self.durability = durability

    def to_handle(self, current_rev: UInt64) -> PayloadHandle:
        return PayloadHandle(
            self.payload,
            self.content_hash,
            self.changed_at,
            current_rev,
            self.durability,
            self.payload.get().effective_bytes(),
        )


struct ActiveFrame(Copyable, Movable):
    """Frame on `QueryDb.active_stack` tracking dependencies and cycles."""

    var key: QueryKey
    var deps: List[QueryKey]
    var dep_min_durability: Durability
    var is_fixed_point: Bool
    var cycle_hit: Bool
    var depends_on_provisional: Bool

    def __init__(out self, key: QueryKey, is_fixed_point: Bool = False):
        self.key = key
        self.deps = List[QueryKey]()
        self.dep_min_durability = Durability.HIGH
        self.is_fixed_point = is_fixed_point
        self.cycle_hit = False
        self.depends_on_provisional = False

    def add_dep(mut self, dep: QueryKey, durability: Durability):
        if dep == self.key and self.is_fixed_point:
            return
        self.dep_min_durability = Durability.min_of(
            self.dep_min_durability, durability
        )
        for i in range(len(self.deps)):
            if self.deps[i] == dep:
                return
        self.deps.append(dep)


struct _ProvisionalEntry(Copyable, Movable):
    var payload: FrozenArc[QueryPayload]
    var value_hash: ValueHash

    def __init__(
        out self, payload: FrozenArc[QueryPayload], value_hash: ValueHash
    ):
        self.payload = payload
        self.value_hash = value_hash


# ===-----------------------------------------------------------------------===#
# Diagnostics / Stats / Reverify / Evaluator Trait
# ===-----------------------------------------------------------------------===#


struct QueryStats(Copyable, Equatable, Movable, Writable):
    """Counters for verifying incremental cutoffs, durability skips, and bounds."""

    var compute_count: UInt64
    var cache_hit_count: UInt64
    var revalidate_check_count: UInt64
    var early_cutoff_count: UInt64
    var skip_by_durability_count: UInt64
    var evict_count: UInt64
    var cycle_count: UInt64
    var fixed_point_iters: UInt64
    var cancel_count: UInt64
    var fuel_exhausted_count: UInt64

    def __init__(out self):
        self.compute_count = 0
        self.cache_hit_count = 0
        self.revalidate_check_count = 0
        self.early_cutoff_count = 0
        self.skip_by_durability_count = 0
        self.evict_count = 0
        self.cycle_count = 0
        self.fixed_point_iters = 0
        self.cancel_count = 0
        self.fuel_exhausted_count = 0

    def reset(mut self):
        self.compute_count = 0
        self.cache_hit_count = 0
        self.revalidate_check_count = 0
        self.early_cutoff_count = 0
        self.skip_by_durability_count = 0
        self.evict_count = 0
        self.cycle_count = 0
        self.fixed_point_iters = 0
        self.cancel_count = 0
        self.fuel_exhausted_count = 0


struct ReverifyReport(Copyable, Movable):
    """Result of `debug_reverify` full from-scratch verification."""

    var ok: Bool
    var checked: Int
    var mismatched_keys: List[QueryKey]
    var message: String

    def __init__(out self):
        self.ok = True
        self.checked = 0
        self.mismatched_keys = List[QueryKey]()
        self.message = String("")


enum CacheStatus(Equatable, ImplicitlyCopyable, Writable):
    """Outcome of checking a memo slot prior to manual query execution."""

    case miss
    case hit
    case needs_dep_check


enum _MaybeChangedOutcome(Equatable, ImplicitlyCopyable):
    case unchanged
    case changed
    case interrupted


struct _MaybeChangedResult(Copyable, Movable):
    var outcome: _MaybeChangedOutcome
    var reason: IndeterminateReason

    def __init__(
        out self,
        outcome: _MaybeChangedOutcome,
        reason: IndeterminateReason = IndeterminateReason.NONE,
    ):
        self.outcome = outcome
        self.reason = reason


trait QueryEvaluator:
    """User-supplied query execution callback for demand-driven `QueryDb.fetch`."""

    def eval_query(
        mut self, mut db: QueryDb, key: QueryKey
    ) -> AnalysisResult[QueryPayload]:
        ...


# ===-----------------------------------------------------------------------===#
# QueryDb
# ===-----------------------------------------------------------------------===#


def _sort_keys(mut keys: List[QueryKey]):
    var n = len(keys)
    for i in range(1, n):
        var k = keys[i]
        var j = i - 1
        while j >= 0 and k.less_than(keys[j]):
            keys[j + 1] = keys[j]
            j -= 1
        keys[j + 1] = k


struct QueryDb(Deinitable, Movable):
    """Salsa-style incremental query database."""

    var revision: Revision
    var inputs: Dict[QueryKey, InputSlot]
    var memos: Dict[QueryKey, MemoEntry]
    var active_stack: List[ActiveFrame]
    var _provisional: Dict[QueryKey, _ProvisionalEntry]
    var fuel: FuelCounter
    var diagnostics: DiagnosticEngine
    var stats: QueryStats
    var per_key_computes: Dict[QueryKey, UInt64]
    var per_key_checks: Dict[QueryKey, UInt64]
    var total_memo_bytes: UInt64
    var _lru_clock: UInt64
    var debug_reverify: Bool
    var bypass_memo: Bool
    var _next_diag_id: UInt32
    var _provisional_deps_scratch: List[Tuple[QueryKey, Durability]]

    def __init__(
        out self,
        fuel_config: FuelConfig = FuelConfig.default(),
        cancel_token: CancelToken = CancelToken.none(),
        debug_reverify: Bool = False,
    ):
        self.revision = Revision(UInt64(1))
        self.inputs = Dict[QueryKey, InputSlot]()
        self.memos = Dict[QueryKey, MemoEntry]()
        self.active_stack = List[ActiveFrame]()
        self._provisional = Dict[QueryKey, _ProvisionalEntry]()
        self.fuel = FuelCounter(fuel_config, cancel_token)
        self.diagnostics = DiagnosticEngine()
        self.stats = QueryStats()
        self.per_key_computes = Dict[QueryKey, UInt64]()
        self.per_key_checks = Dict[QueryKey, UInt64]()
        self.total_memo_bytes = 0
        self._lru_clock = 0
        self.debug_reverify = debug_reverify
        self.bypass_memo = False
        self._next_diag_id = 0
        self._provisional_deps_scratch = List[Tuple[QueryKey, Durability]]()

    def _next_lru_tick(mut self) -> UInt64:
        self._lru_clock += UInt64(1)
        return self._lru_clock

    def _inc_key_compute(mut self, key: QueryKey):
        if case .some(cur) = self.per_key_computes.find(key):
            self.per_key_computes[key] = cur + UInt64(1)
        else:
            self.per_key_computes[key] = UInt64(1)

    def _inc_key_check(mut self, key: QueryKey):
        if case .some(cur) = self.per_key_checks.find(key):
            self.per_key_checks[key] = cur + UInt64(1)
        else:
            self.per_key_checks[key] = UInt64(1)

    def key_compute_count(self, key: QueryKey) -> UInt64:
        if case .some(cur) = self.per_key_computes.find(key):
            return cur
        return UInt64(0)

    def key_check_count(self, key: QueryKey) -> UInt64:
        if case .some(cur) = self.per_key_checks.find(key):
            return cur
        return UInt64(0)

    def _emit_diag(mut self, code: String, message: String) -> DiagId:
        var id = DiagId(self._next_diag_id)
        self._next_diag_id += UInt32(1)
        var span = TextSpan(
            String("<query_db>"), UInt32(0), UInt32(0), UInt32(1), UInt32(1)
        )
        var diag = Diagnostic(
            id=id,
            severity=Severity.ERROR,
            code=code,
            message=message,
            span=span,
            notes=List[DiagNote](),
            depends_on_indeterminate=False,
        )
        return self.diagnostics.emit(diag^)

    def set_cancel_token(mut self, token: CancelToken):
        self.fuel.set_cancel_token(token)

    def reset_fuel(mut self):
        self.fuel.reset()

    def current_revision(self) -> UInt64:
        return self.revision.value

    def memo_count(self) -> Int:
        return len(self.memos)

    def _record_dep_on_parent(
        mut self, dep: QueryKey, durability: Durability
    ):
        var n = len(self.active_stack)
        if n > 0:
            self.active_stack[n - 1].add_dep(dep, durability)

    def _propagate_provisional_to_parent(mut self):
        var n = len(self.active_stack)
        if n > 0:
            self.active_stack[n - 1].depends_on_provisional = True

    def _is_on_active_stack(self, key: QueryKey) -> Int:
        var idx = len(self.active_stack) - 1
        while idx >= 0:
            if self.active_stack[idx].key == key:
                return idx
            idx -= 1
        return -1

    # ------------------------------------------------------------------
    # Input Slots
    # ------------------------------------------------------------------

    def set_input(
        mut self,
        key: QueryKey,
        content_hash: ValueHash,
        durability: Durability,
        var payload: QueryPayload = QueryPayload.empty(),
    ) -> Bool:
        """Update an input slot with early cutoff when `content_hash` is unchanged.

        Returns `True` iff the database revision actually advanced.
        """
        var arc = FrozenArc[QueryPayload](payload^)
        if case .some(existing) = self.inputs.find(key):
            if (
                existing.content_hash == content_hash
                and existing.durability == durability
            ):
                return False
            var bump_dur = Durability.max_of(existing.durability, durability)
            if existing.content_hash == content_hash:
                # Durability changed without content change: still bump the
                # affected watermark so queries cached at the old durability revalidate.
                var rev = self.revision.bump(bump_dur)
                self.inputs[key] = InputSlot(
                    key, content_hash, arc, existing.changed_at, durability
                )
                _ = rev
                return True
            var new_rev = self.revision.bump(bump_dur)
            self.inputs[key] = InputSlot(
                key, content_hash, arc, new_rev, durability
            )
            return True

        var new_rev = self.revision.bump(durability)
        self.inputs[key] = InputSlot(
            key, content_hash, arc, new_rev, durability
        )
        return True

    def set_input_u64(
        mut self, key: QueryKey, value: UInt64, durability: Durability
    ) -> Bool:
        var p = QueryPayload.from_u64(value)
        var h = p.content_hash()
        return self.set_input(key, h, durability, p^)

    def set_input_bytes(
        mut self,
        key: QueryKey,
        data: Span[UInt8, _],
        durability: Durability,
    ) -> Bool:
        var p = QueryPayload.from_bytes(data)
        var h = p.content_hash()
        return self.set_input(key, h, durability, p^)

    def read_input(
        mut self, key: QueryKey
    ) -> AnalysisResult[PayloadHandle]:
        """Read an input slot and record its dependency edge on the active frame."""
        if self.fuel.check_cancel() != IndeterminateReason.NONE:
            self.stats.cancel_count += UInt64(1)
            return AnalysisResult[PayloadHandle].indeterminate(
                IndeterminateReason.CANCELLED
            )
        if case .some(slot) = self.inputs.find(key):
            if not self.bypass_memo:
                self._record_dep_on_parent(key, slot.durability)
            return AnalysisResult[PayloadHandle].known(
                slot.to_handle(self.revision.value)
            )
        return AnalysisResult[PayloadHandle].indeterminate(
            IndeterminateReason.UNRESOLVED_IMPORT
        )

    def peek_input_untracked(
        self, key: QueryKey
    ) -> Optional[PayloadHandle]:
        """Read an input without recording a dependency (for tests / debug_reverify)."""
        if case .some(slot) = self.inputs.find(key):
            return Optional(slot.to_handle(self.revision.value))
        return None

    # ------------------------------------------------------------------
    # Manual Dependency Recording (`begin_query` / `end_query`)
    # ------------------------------------------------------------------

    def record_dep(mut self, dep: QueryKey, durability: Durability):
        """Explicitly attach a dependency edge onto the top active query frame."""
        self._record_dep_on_parent(dep, durability)

    def check_memo(mut self, key: QueryKey) -> CacheStatus:
        """Fast cache/durability check for manual query callers."""
        if self.bypass_memo:
            return CacheStatus.miss
        if case .some(entry) = self.memos.find(key):
            if entry.verified_at == self.revision.value:
                self.stats.cache_hit_count += UInt64(1)
                self._touch_memo(key)
                self._record_dep_on_parent(key, entry.durability)
                return CacheStatus.hit
            if self.revision.can_skip_revalidation(
                entry.durability, entry.verified_at
            ):
                self.stats.skip_by_durability_count += UInt64(1)
                self._mark_verified_now(key)
                self._record_dep_on_parent(key, entry.durability)
                return CacheStatus.hit
            return CacheStatus.needs_dep_check
        return CacheStatus.miss

    def get_memo_handle(self, key: QueryKey) -> Optional[PayloadHandle]:
        if case .some(entry) = self.memos.find(key):
            return Optional(entry.to_handle())
        return None

    def _touch_memo(mut self, key: QueryKey):
        var tick = self._next_lru_tick()
        try:
            self.memos[key].lru_tick = tick
        except:
            pass

    def _mark_verified_now(mut self, key: QueryKey):
        var tick = self._next_lru_tick()
        var rev = self.revision.value
        try:
            self.memos[key].verified_at = rev
            self.memos[key].lru_tick = tick
        except:
            pass

    def begin_query(mut self, key: QueryKey) -> IndeterminateReason:
        """Push an active frame for manual query execution.

        Checks `CancelToken`, cycle detection, and fuel step/depth limits.
        """
        if self.fuel.check_cancel() != IndeterminateReason.NONE:
            self.stats.cancel_count += UInt64(1)
            return IndeterminateReason.CANCELLED
        if self._is_on_active_stack(key) >= 0:
            self.stats.cycle_count += UInt64(1)
            _ = self._emit_diag(
                String("E_QUERY_CYCLE"),
                String("cyclic query dependency detected"),
            )
            return IndeterminateReason.CYCLE
        var step_r = self.fuel.consume(1)
        if step_r != IndeterminateReason.NONE:
            self._handle_fuel_or_cancel(step_r)
            return step_r
        var depth_r = self.fuel.enter_depth()
        if depth_r != IndeterminateReason.NONE:
            self._handle_fuel_or_cancel(depth_r)
            return depth_r
        self.active_stack.append(ActiveFrame(key))
        self.stats.compute_count += UInt64(1)
        self._inc_key_compute(key)
        return IndeterminateReason.NONE

    def abort_query(mut self):
        """Pop the active frame without committing a memo (on failure/cancel)."""
        if len(self.active_stack) > 0:
            _ = self.active_stack.pop()
        self.fuel.leave_depth()

    def end_query(
        mut self,
        key: QueryKey,
        var payload: QueryPayload,
        value_hash: Optional[ValueHash] = None,
        arena_bytes: UInt64 = 0,
    ) -> PayloadHandle:
        """Pop the active frame and commit the result with early cutoff."""
        var frame = ActiveFrame(key)
        if len(self.active_stack) > 0:
            frame = self.active_stack.pop()
        self.fuel.leave_depth()

        var h = (
            value_hash.value() if value_hash else payload.content_hash()
        )
        var bytes_used = (
            arena_bytes if arena_bytes > UInt64(0) else payload.effective_bytes()
        )
        var arc = FrozenArc[QueryPayload](payload^)
        return self._commit_memo(key, arc, h, frame^, bytes_used)

    def _commit_memo(
        mut self,
        key: QueryKey,
        arc: FrozenArc[QueryPayload],
        value_hash: ValueHash,
        var frame: ActiveFrame,
        arena_bytes: UInt64,
    ) -> PayloadHandle:
        var rev = self.revision.value
        var changed_at = rev
        var dur = frame.dep_min_durability

        if case .some(prev) = self.memos.find(key):
            if prev.value_hash == value_hash:
                # Early cutoff: equal value preserves old changed_at.
                changed_at = prev.changed_at
                self.stats.early_cutoff_count += UInt64(1)
            if self.total_memo_bytes >= prev.arena_bytes:
                self.total_memo_bytes -= prev.arena_bytes
            else:
                self.total_memo_bytes = 0

        var tick = self._next_lru_tick()
        var entry = MemoEntry(
            key=key,
            payload=arc,
            value_hash=value_hash,
            verified_at=rev,
            changed_at=changed_at,
            durability=dur,
            deps=frame.deps.copy(),
            arena_bytes=arena_bytes,
            lru_tick=tick,
        )
        var handle = entry.to_handle()
        self.memos[key] = entry^
        self.total_memo_bytes += arena_bytes
        self._record_dep_on_parent(key, dur)
        return handle^

    def _handle_fuel_or_cancel(mut self, reason: IndeterminateReason):
        if reason == IndeterminateReason.CANCELLED:
            self.stats.cancel_count += UInt64(1)
        elif reason == IndeterminateReason.FUEL_EXHAUSTED:
            self.stats.fuel_exhausted_count += UInt64(1)
            _ = self._emit_diag(
                String("E_FUEL_EXHAUSTED"),
                self.fuel.diagnostic_msg
                if self.fuel.diagnostic_msg.byte_length() > 0
                else String("evaluation limit exceeded"),
            )

    # ------------------------------------------------------------------
    # Demand-Driven Red/Green Fetch & Revalidation
    # ------------------------------------------------------------------

    def _maybe_changed_after[
        E: QueryEvaluator
    ](
        mut self, key: QueryKey, after_rev: UInt64, mut evaluator: E
    ) -> _MaybeChangedResult:
        if self.fuel.check_cancel() != IndeterminateReason.NONE:
            self.stats.cancel_count += UInt64(1)
            return _MaybeChangedResult(
                _MaybeChangedOutcome.interrupted,
                IndeterminateReason.CANCELLED,
            )

        # Input leaf check.
        if case .some(slot) = self.inputs.find(key):
            self.stats.revalidate_check_count += UInt64(1)
            self._inc_key_check(key)
            if slot.changed_at > after_rev:
                return _MaybeChangedResult(_MaybeChangedOutcome.changed)
            return _MaybeChangedResult(_MaybeChangedOutcome.unchanged)

        # Derived query memo check.
        var found = False
        var m_changed: UInt64 = 0
        var m_verified: UInt64 = 0
        var m_dur = Durability.LOW
        if case .some(entry) = self.memos.find(key):
            found = True
            m_changed = entry.changed_at
            m_verified = entry.verified_at
            m_dur = entry.durability

        if not found:
            # Evicted or never cached: must recompute.
            return _MaybeChangedResult(_MaybeChangedOutcome.changed)

        # Already known dirty relative to caller's `after_rev`.
        if m_changed > after_rev:
            self.stats.revalidate_check_count += UInt64(1)
            self._inc_key_check(key)
            return _MaybeChangedResult(_MaybeChangedOutcome.changed)

        # Already verified green at the current revision.
        if m_verified == self.revision.value:
            return _MaybeChangedResult(_MaybeChangedOutcome.unchanged)

        # Durability skip: no input at <= m_dur changed since m_verified.
        if self.revision.can_skip_revalidation(m_dur, m_verified):
            self.stats.skip_by_durability_count += UInt64(1)
            self._mark_verified_now(key)
            if m_changed > after_rev:
                return _MaybeChangedResult(_MaybeChangedOutcome.changed)
            return _MaybeChangedResult(_MaybeChangedOutcome.unchanged)

        # Must revalidate recursively (counts as a revalidation check on `key`).
        self.stats.revalidate_check_count += UInt64(1)
        self._inc_key_check(key)
        var recomputed = self._fetch_inner(
            key, evaluator, force_recompute=False, record_on_parent=False
        )
        if not recomputed.is_known():
            var r = recomputed.reason
            if r == IndeterminateReason.NONE:
                r = IndeterminateReason.UPSTREAM_ERROR
            return _MaybeChangedResult(_MaybeChangedOutcome.interrupted, r)

        if recomputed.value.value().changed_at > after_rev:
            return _MaybeChangedResult(_MaybeChangedOutcome.changed)
        return _MaybeChangedResult(_MaybeChangedOutcome.unchanged)

    def _check_memo_deps[
        E: QueryEvaluator
    ](
        mut self, key: QueryKey, mut evaluator: E
    ) -> _MaybeChangedResult:
        var saved_verified: UInt64
        var deps_copy: List[QueryKey]
        if case .some(entry) = self.memos.find(key):
            saved_verified = entry.verified_at
            deps_copy = entry.deps.copy()
        else:
            return _MaybeChangedResult(_MaybeChangedOutcome.changed)

        for i in range(len(deps_copy)):
            var dep_res = self._maybe_changed_after(
                deps_copy[i], saved_verified, evaluator
            )
            if dep_res.outcome != _MaybeChangedOutcome.unchanged:
                return dep_res^
        return _MaybeChangedResult(_MaybeChangedOutcome.unchanged)

    def fetch[
        E: QueryEvaluator
    ](mut self, key: QueryKey, mut evaluator: E) -> AnalysisResult[PayloadHandle]:
        """Demand-driven Salsa query fetch with red/green revalidation and cutoff."""
        return self._fetch_inner(
            key, evaluator, force_recompute=False, record_on_parent=True
        )

    def _fetch_inner[
        E: QueryEvaluator
    ](
        mut self,
        key: QueryKey,
        mut evaluator: E,
        force_recompute: Bool,
        record_on_parent: Bool = True,
    ) -> AnalysisResult[PayloadHandle]:
        if self.fuel.check_cancel() != IndeterminateReason.NONE:
            self.stats.cancel_count += UInt64(1)
            return AnalysisResult[PayloadHandle].indeterminate(
                IndeterminateReason.CANCELLED
            )

        # Input slot lookup.
        if case .some(slot) = self.inputs.find(key):
            if record_on_parent and not self.bypass_memo:
                self._record_dep_on_parent(key, slot.durability)
            return AnalysisResult[PayloadHandle].known(
                slot.to_handle(self.revision.value)
            )

        # Active stack cycle / fixed-point check.
        var active_idx = self._is_on_active_stack(key)
        if active_idx >= 0 and not self.bypass_memo:
            if case .some(prov) = self._provisional.find(key):
                self.active_stack[active_idx].cycle_hit = True
                # Mark all intervening frames provisional so they don't commit
                # stale intermediate values computed from a provisional seed.
                for j in range(active_idx + 1, len(self.active_stack)):
                    self.active_stack[j].depends_on_provisional = True
                if record_on_parent:
                    self._record_dep_on_parent(key, Durability.HIGH)
                return AnalysisResult[PayloadHandle].known(
                    PayloadHandle(
                        prov.payload,
                        prov.value_hash,
                        self.revision.value,
                        self.revision.value,
                        Durability.HIGH,
                        prov.payload.get().effective_bytes(),
                    )
                )
            self.stats.cycle_count += UInt64(1)
            _ = self._emit_diag(
                String("E_QUERY_CYCLE"),
                String("cyclic query dependency detected"),
            )
            return AnalysisResult[PayloadHandle].indeterminate(
                IndeterminateReason.CYCLE
            )

        # Fast memo check before consuming recompute depth/fuel.
        if not self.bypass_memo and not force_recompute:
            var found_memo = False
            var m_verified: UInt64 = 0
            var m_dur = Durability.LOW
            if case .some(entry) = self.memos.find(key):
                found_memo = True
                m_verified = entry.verified_at
                m_dur = entry.durability

            if found_memo:
                if m_verified == self.revision.value:
                    self.stats.cache_hit_count += UInt64(1)
                    self._touch_memo(key)
                    if case .some(e2) = self.memos.find(key):
                        if record_on_parent:
                            self._record_dep_on_parent(key, e2.durability)
                        return AnalysisResult[PayloadHandle].known(
                            e2.to_handle()
                        )
                if self.revision.can_skip_revalidation(m_dur, m_verified):
                    self.stats.skip_by_durability_count += UInt64(1)
                    self._mark_verified_now(key)
                    if case .some(e3) = self.memos.find(key):
                        if record_on_parent:
                            self._record_dep_on_parent(key, e3.durability)
                        return AnalysisResult[PayloadHandle].known(
                            e3.to_handle()
                        )

                # Red/green check dependencies before recomputing `key`.
                var check_res = self._check_memo_deps(key, evaluator)
                if check_res.outcome == _MaybeChangedOutcome.interrupted:
                    return AnalysisResult[PayloadHandle].indeterminate(
                        check_res.reason
                    )
                if check_res.outcome == _MaybeChangedOutcome.unchanged:
                    self._mark_verified_now(key)
                    if case .some(e4) = self.memos.find(key):
                        if record_on_parent:
                            self._record_dep_on_parent(key, e4.durability)
                        return AnalysisResult[PayloadHandle].known(
                            e4.to_handle()
                        )

        # Fuel step & recursion depth check for actual evaluation.
        var step_r = self.fuel.consume(1)
        if step_r != IndeterminateReason.NONE:
            self._handle_fuel_or_cancel(step_r)
            return AnalysisResult[PayloadHandle].indeterminate(step_r)
        var depth_r = self.fuel.enter_depth()
        if depth_r != IndeterminateReason.NONE:
            self._handle_fuel_or_cancel(depth_r)
            return AnalysisResult[PayloadHandle].indeterminate(depth_r)

        self.active_stack.append(ActiveFrame(key))
        self.stats.compute_count += UInt64(1)
        self._inc_key_compute(key)

        var eval_res = evaluator.eval_query(self, key)

        var frame = self.active_stack.pop()
        self.fuel.leave_depth()

        if eval_res.is_indeterminate():
            return AnalysisResult[PayloadHandle].indeterminate(eval_res.reason)
        if eval_res.is_failed():
            return AnalysisResult[PayloadHandle].failed(eval_res.diag_id)

        var payload = eval_res.value.take()
        var val_hash = payload.content_hash()
        var bytes_used = payload.effective_bytes()
        var arc = FrozenArc[QueryPayload](payload^)

        if self.bypass_memo:
            return AnalysisResult[PayloadHandle].known(
                PayloadHandle(
                    arc,
                    val_hash,
                    self.revision.value,
                    self.revision.value,
                    frame.dep_min_durability,
                    bytes_used,
                )
            )

        if frame.depends_on_provisional:
            # Propagate underlying non-provisional deps up so the enclosing
            # fixed-point leader records sound invalidation edges.
            self._propagate_provisional_to_parent()
            for i in range(len(frame.deps)):
                var dk = frame.deps[i]
                if not (dk in self._provisional):
                    var ddur = self._dep_durability_of(dk)
                    self._record_dep_on_parent(dk, ddur)
            return AnalysisResult[PayloadHandle].known(
                PayloadHandle(
                    arc,
                    val_hash,
                    self.revision.value,
                    self.revision.value,
                    frame.dep_min_durability,
                    bytes_used,
                )
            )

        var handle = self._commit_memo(key, arc, val_hash, frame^, bytes_used)
        return AnalysisResult[PayloadHandle].known(handle^)

    def _dep_durability_of(self, key: QueryKey) -> Durability:
        if case .some(slot) = self.inputs.find(key):
            return slot.durability
        if case .some(entry) = self.memos.find(key):
            return entry.durability
        return Durability.LOW

    def fetch_fixed_point[
        E: QueryEvaluator
    ](
        mut self,
        key: QueryKey,
        var initial_value: QueryPayload,
        max_iters: UInt32,
        mut evaluator: E,
    ) -> AnalysisResult[PayloadHandle]:
        """Demand-driven fixed-point query evaluation for cyclic equations.

        Uses `initial_value` on re-entrant cycle edges and iterates until the
        computed `ValueHash` stabilizes or `max_iters` is exhausted (emitting
        `E_CYCLE_NONCONVERGENT` and returning `Indeterminate(CYCLE)`).
        """
        if self.fuel.check_cancel() != IndeterminateReason.NONE:
            self.stats.cancel_count += UInt64(1)
            return AnalysisResult[PayloadHandle].indeterminate(
                IndeterminateReason.CANCELLED
            )

        # Reuse cached converged result if green.
        if not self.bypass_memo:
            if case .some(entry) = self.memos.find(key):
                if entry.verified_at == self.revision.value:
                    self.stats.cache_hit_count += UInt64(1)
                    self._touch_memo(key)
                    self._record_dep_on_parent(key, entry.durability)
                    return AnalysisResult[PayloadHandle].known(
                        entry.to_handle()
                    )
                if self.revision.can_skip_revalidation(
                    entry.durability, entry.verified_at
                ):
                    self.stats.skip_by_durability_count += UInt64(1)
                    self._mark_verified_now(key)
                    if case .some(e2) = self.memos.find(key):
                        self._record_dep_on_parent(key, e2.durability)
                        return AnalysisResult[PayloadHandle].known(
                            e2.to_handle()
                        )
                var check_res = self._check_memo_deps(key, evaluator)
                if check_res.outcome == _MaybeChangedOutcome.interrupted:
                    return AnalysisResult[PayloadHandle].indeterminate(
                        check_res.reason
                    )
                if check_res.outcome == _MaybeChangedOutcome.unchanged:
                    self._mark_verified_now(key)
                    if case .some(e3) = self.memos.find(key):
                        self._record_dep_on_parent(key, e3.durability)
                        return AnalysisResult[PayloadHandle].known(
                            e3.to_handle()
                        )

        # Nested re-entry into an already active fixed-point key.
        var active_idx = self._is_on_active_stack(key)
        if active_idx >= 0:
            if case .some(prov) = self._provisional.find(key):
                self.active_stack[active_idx].cycle_hit = True
                for j in range(active_idx + 1, len(self.active_stack)):
                    self.active_stack[j].depends_on_provisional = True
                self._record_dep_on_parent(key, Durability.HIGH)
                return AnalysisResult[PayloadHandle].known(
                    PayloadHandle(
                        prov.payload,
                        prov.value_hash,
                        self.revision.value,
                        self.revision.value,
                        Durability.HIGH,
                        prov.payload.get().effective_bytes(),
                    )
                )

        var cur_hash = initial_value.content_hash()
        var cur_arc = FrozenArc[QueryPayload](initial_value^)
        self._provisional[key] = _ProvisionalEntry(cur_arc, cur_hash)

        var limit = max_iters if max_iters > UInt32(0) else UInt32(1)
        for _ in range(Int(limit)):
            var step_r = self.fuel.consume(1)
            if step_r != IndeterminateReason.NONE:
                self._drop_provisional(key)
                self._handle_fuel_or_cancel(step_r)
                return AnalysisResult[PayloadHandle].indeterminate(step_r)
            var depth_r = self.fuel.enter_depth()
            if depth_r != IndeterminateReason.NONE:
                self._drop_provisional(key)
                self._handle_fuel_or_cancel(depth_r)
                return AnalysisResult[PayloadHandle].indeterminate(depth_r)

            self.active_stack.append(ActiveFrame(key, is_fixed_point=True))
            self.stats.compute_count += UInt64(1)
            self._inc_key_compute(key)
            self.stats.fixed_point_iters += UInt64(1)

            var eval_res = evaluator.eval_query(self, key)

            var frame = self.active_stack.pop()
            self.fuel.leave_depth()

            if eval_res.is_indeterminate():
                self._drop_provisional(key)
                return AnalysisResult[PayloadHandle].indeterminate(
                    eval_res.reason
                )
            if eval_res.is_failed():
                self._drop_provisional(key)
                return AnalysisResult[PayloadHandle].failed(eval_res.diag_id)

            var next_payload = eval_res.value.take()
            var next_hash = next_payload.content_hash()
            var next_bytes = next_payload.effective_bytes()
            var next_arc = FrozenArc[QueryPayload](next_payload^)

            if (not frame.cycle_hit) or (next_hash == cur_hash):
                self._drop_provisional(key)
                if self.bypass_memo:
                    return AnalysisResult[PayloadHandle].known(
                        PayloadHandle(
                            next_arc,
                            next_hash,
                            self.revision.value,
                            self.revision.value,
                            frame.dep_min_durability,
                            next_bytes,
                        )
                    )
                var handle = self._commit_memo(
                    key, next_arc, next_hash, frame^, next_bytes
                )
                return AnalysisResult[PayloadHandle].known(handle^)

            # Advance provisional seed for next fixed-point iteration.
            cur_arc = next_arc
            cur_hash = next_hash
            self._provisional[key] = _ProvisionalEntry(cur_arc, cur_hash)

        self._drop_provisional(key)
        self.stats.cycle_count += UInt64(1)
        _ = self._emit_diag(
            String("E_CYCLE_NONCONVERGENT"),
            String(
                "fixed-point query did not converge within iteration bound"
            ),
        )
        return AnalysisResult[PayloadHandle].indeterminate(
            IndeterminateReason.CYCLE
        )

    def _drop_provisional(mut self, key: QueryKey):
        if key in self._provisional:
            try:
                _ = self._provisional.pop(key)
            except:
                pass

    # ------------------------------------------------------------------
    # LRU Eviction
    # ------------------------------------------------------------------

    def _is_dep_of_other_memo(self, candidate: QueryKey) -> Bool:
        for entry_ref in self.memos.items():
            if entry_ref.key == candidate:
                continue
            for i in range(len(entry_ref.value.deps)):
                if entry_ref.value.deps[i] == candidate:
                    return True
        return False

    def evict_lru(
        mut self,
        max_bytes: UInt64,
        min_durability_keep: Durability = Durability.HIGH,
    ) -> Int:
        """Evict coldest memos with `durability < min_durability_keep` until
        `total_memo_bytes <= max_bytes`, preferring leaf memos first.
        """
        var evicted = 0
        while self.total_memo_bytes > max_bytes:
            var found_leaf = False
            var best_leaf_key = QueryKey.make(0, 0, 0)
            var best_leaf_tick: UInt64 = UInt64.max

            var found_any = False
            var best_any_key = QueryKey.make(0, 0, 0)
            var best_any_tick: UInt64 = UInt64.max

            var keys = List[QueryKey](capacity=len(self.memos))
            for k_ref in self.memos.keys():
                keys.append(k_ref)

            for i in range(len(keys)):
                var k = keys[i]
                if self._is_on_active_stack(k) >= 0:
                    continue
                if case .some(entry) = self.memos.find(k):
                    if entry.durability >= min_durability_keep:
                        continue
                    var tick = entry.lru_tick
                    if (not found_any) or tick < best_any_tick:
                        found_any = True
                        best_any_key = k
                        best_any_tick = tick
                    if not self._is_dep_of_other_memo(k):
                        if (not found_leaf) or tick < best_leaf_tick:
                            found_leaf = True
                            best_leaf_key = k
                            best_leaf_tick = tick

            if not found_any:
                break

            var victim = best_leaf_key if found_leaf else best_any_key
            try:
                var removed = self.memos.pop(victim)
                if self.total_memo_bytes >= removed.arena_bytes:
                    self.total_memo_bytes -= removed.arena_bytes
                else:
                    self.total_memo_bytes = 0
                self.stats.evict_count += UInt64(1)
                evicted += 1
            except:
                break

        return evicted

    # ------------------------------------------------------------------
    # Debug Re-Verify Mode
    # ------------------------------------------------------------------

    def reverify_all[E: QueryEvaluator](
        mut self, mut evaluator: E
    ) -> ReverifyReport:
        """Recompute every cached memo from scratch and assert equality."""
        var report = ReverifyReport()
        var keys = List[QueryKey](capacity=len(self.memos))
        for k_ref in self.memos.keys():
            keys.append(k_ref)
        _sort_keys(keys)

        var prev_bypass = self.bypass_memo
        var prev_fuel = self.fuel.config
        self.bypass_memo = True
        self.fuel.config = FuelConfig.unlimited()

        for i in range(len(keys)):
            var k = keys[i]
            var expected_hash: ValueHash
            var expected_arc: Optional[FrozenArc[QueryPayload]]
            if case .some(entry) = self.memos.find(k):
                expected_hash = entry.value_hash
                expected_arc = Optional(entry.payload)
            else:
                continue

            report.checked += 1
            var fresh = self._fetch_inner(k, evaluator, force_recompute=True)
            if not fresh.is_known():
                report.ok = False
                report.mismatched_keys.append(k)
                if report.message.byte_length() == 0:
                    report.message = String(
                        t"debug_reverify failed: query {k} did not return known value"
                    )
                continue

            var fval = fresh.value.value().copy()
            var same = (fval.value_hash == expected_hash) and (
                fval.arc.get().equals_payload(expected_arc.value().get())
            )
            if not same:
                report.ok = False
                report.mismatched_keys.append(k)
                if report.message.byte_length() == 0:
                    report.message = String(
                        t"debug_reverify mismatch for {k}: cached={expected_hash} fresh={fval.value_hash} (missing dependency edge?)"
                    )

        self.bypass_memo = prev_bypass
        self.fuel.config = prev_fuel
        return report^

    def verify_or_raise[E: QueryEvaluator](mut self, mut evaluator: E) raises:
        """Run `reverify_all` and raise `Error` if any memo differs."""
        var report = self.reverify_all(evaluator)
        if not report.ok:
            raise Error(report.message)

    def commit_revision_and_verify[
        E: QueryEvaluator
    ](mut self, mut evaluator: E) raises -> ReverifyReport:
        """When `debug_reverify` is enabled, verify all cached memos and raise on mismatch."""
        if not self.debug_reverify:
            return ReverifyReport()
        var report = self.reverify_all(evaluator)
        if not report.ok:
            raise Error(report.message)
        return report^


# ===-----------------------------------------------------------------------===#
# In-Flight Query Deduplication (`OneshotChannel` in `FiberExecutor`)
# ===-----------------------------------------------------------------------===#


struct _InFlightWaiters(Deinitable, Movable):
    var waiters: List[OneshotSender[SendQueryPayload]]

    def __init__(out self):
        self.waiters = List[OneshotSender[SendQueryPayload]]()

    def __init__(out self, *, deinit move: Self):
        self.waiters = move.waiters^


trait AsyncQueryCompute:
    """Cooperative compute callback executed once by the single-flight leader."""

    def compute[
        P: Proactor
    ](
        mut self, mut io: FiberIo[P], key: QueryKey
    ) raises IoError -> SendQueryPayload:
        ...


struct InFlightDedup(Deinitable, not Movable):
    """Fiber-parked single-flight query deduplicator backed by `OneshotChannel`.

    Ported from S0 spike (`InFlightQueryCache`):
    - Drops `SpinLock` before parking waiters on `io.async_op(rx^)`.
    - Runs compute exactly once when N concurrent fibers request the same key.
    - Propagates `IoError.CANCELED` to all parked waiters if the leader fails.
    """

    var lock: SpinLock
    var completed: Dict[QueryKey, SendQueryPayload]
    var inflight: Dict[QueryKey, _InFlightWaiters]
    var compute_calls: Atomic[Int]
    var waiter_parks: Atomic[Int]
    var cache_hits: Atomic[Int]
    var leader_tid: UInt
    var waiter_tid: UInt

    def __init__(out self):
        self.lock = SpinLock()
        self.completed = Dict[QueryKey, SendQueryPayload]()
        self.inflight = Dict[QueryKey, _InFlightWaiters]()
        self.compute_calls = Atomic[Int](0)
        self.waiter_parks = Atomic[Int](0)
        self.cache_hits = Atomic[Int](0)
        self.leader_tid = 0
        self.waiter_tid = 0

    def clear(mut self):
        """Clear completed cache entries (e.g., on revision advance)."""
        self.lock.lock()
        self.completed.clear()
        self.lock.unlock()

    def invalidate(mut self, key: QueryKey):
        self.lock.lock()
        if key in self.completed:
            try:
                _ = self.completed.pop(key)
            except:
                pass
        self.lock.unlock()

    def inflight_count(mut self) -> Int:
        self.lock.lock()
        var n = len(self.inflight)
        self.lock.unlock()
        return n

    def run[
        P: Proactor,
        C: AsyncQueryCompute,
    ](
        mut self,
        mut io: FiberIo[P],
        key: QueryKey,
        mut compute: C,
    ) raises IoError -> SendQueryPayload:
        var my_tid = pthread_self()
        self.lock.lock()
        if case .some(cached) = self.completed.find(key):
            _ = self.cache_hits.fetch_add[ordering=.relaxed](1)
            self.lock.unlock()
            return cached.copy()

        if key in self.inflight:
            var tx, rx = oneshot_channel[SendQueryPayload]()
            try:
                self.inflight[key].waiters.append(tx^)
            except:
                self.lock.unlock()
                raise IoError.INVAL
            _ = self.waiter_parks.fetch_add[ordering=.relaxed](1)
            self.waiter_tid = my_tid
            self.lock.unlock()
            # Park fiber cooperatively (0 OS threads blocked).
            return io.async_op(rx^)

        self.inflight[key] = _InFlightWaiters()
        self.leader_tid = my_tid
        self.lock.unlock()

        _ = self.compute_calls.fetch_add[ordering=.relaxed](1)
        var result: SendQueryPayload
        try:
            result = compute.compute(io, key)
        except err:
            var fail_entry: _InFlightWaiters
            self.lock.lock()
            try:
                fail_entry = self.inflight.pop(key)
            except:
                self.lock.unlock()
                raise err.copy()
            self.lock.unlock()
            while len(fail_entry.waiters) > 0:
                var w = fail_entry.waiters.pop()
                w^.close()
            raise err.copy()

        var done_entry: _InFlightWaiters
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
