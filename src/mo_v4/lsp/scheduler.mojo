"""Concurrent priority scheduler, adaptive debouncer, and cancellation manager for `mo_v4.lsp`.

Architecture:
- Uses `perno` `Runtime[NoopProactor]` with hybrid P-core / E-core pools and
  `poll_io_on_heartbeat=True` for interactive requests.
- Priority buckets (strictly lowest number first):
  0. `PRIO_CANCEL` (`$/cancelRequest` -> immediate `StopSource.request_stop()`)
  1. `PRIO_LATENCY` (completion / signatureHelp -> `TaskPriority.LATENCY` on P-cores)
  2. `PRIO_INTERACTIVE` (hover / definition / references / etc.)
  3. `PRIO_SEMANTIC` (visible-range semantic tokens / documentSymbol / folding / selection)
  4. `PRIO_OPEN_DIAG` (open-file diagnostics after adaptive debounce)
  5. `PRIO_WORKSPACE` (workspace diagnostics & indexing via `submit_ecore_offload`)
- Adaptive debounce (`75–150 ms`) backed by `perno.spi.TimingWheel` (and
  `TimeoutStopGuard` in the `SimProactor`-testable async harness).
- Immutable `FrozenArc[DocSnapshot]` store so latency-sensitive requests skip
  debounce and read the latest buffer snapshot without blocking writers.
- Bounded `CancelledIdSet` cleared on request completion, returning
  `-32800 RequestCancelled` or `-32801 ContentModified`.
"""

from std.atomic import Atomic, Ordering
from std.collections import Dict, List, Optional
from std.memory import (
    Allocation,
    ArcPointer,
    Layout,
    MutOpaquePointer,
    MutPointer,
    Pointer,
    alloc,
    dealloc,
)
from std.sys import inlined_assembly, stderr

from mo_v4.base import CancelToken, FileId, FrozenArc, fnv1a_64_str
from perno import (
    Duration,
    FiberIo,
    IoError,
    IoGroup,
    Runtime,
    RuntimeConfig,
    StopSource,
    StopToken,
    TaskPriority,
    TimeoutStopGuard,
)
from perno.spi import (
    CalibratedClock,
    ComputeCtx,
    IntrusiveOpHeader,
    NoopProactor,
    OpKind,
    Send,
    SimProactor,
    SleepSender,
    SpinLock,
    Sync,
    TimerNode,
    TimingWheel,
    WithStopToken,
    WorkerHandle,
)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

comptime PRIO_CANCEL: UInt8 = UInt8(0)
comptime PRIO_LATENCY: UInt8 = UInt8(1)
comptime PRIO_INTERACTIVE: UInt8 = UInt8(2)
comptime PRIO_SEMANTIC: UInt8 = UInt8(3)
comptime PRIO_OPEN_DIAG: UInt8 = UInt8(4)
comptime PRIO_WORKSPACE: UInt8 = UInt8(5)
comptime PRIO_LEVEL_COUNT: Int = 6

comptime CANCEL_NONE: UInt8 = UInt8(0)
comptime CANCEL_REQUESTED: UInt8 = UInt8(1)
comptime CANCEL_CONTENT_MODIFIED: UInt8 = UInt8(2)

comptime SCHED_ERR_REQUEST_CANCELLED: Int64 = -32800
comptime SCHED_ERR_CONTENT_MODIFIED: Int64 = -32801

comptime DEFAULT_DEBOUNCE_MIN_MS: Int = 75
comptime DEFAULT_DEBOUNCE_MAX_MS: Int = 150
comptime DEFAULT_MAX_CANCELLED_IDS: Int = 1024


@inline(.always)
def _pin_keep_alive(p: MutOpaquePointer[MutUnsafeUntrackedOrigin]):
    inlined_assembly[
        "", NoneType, constraints="r,~{memory}", has_side_effect=True
    ](p)


@inline(.never)
def _log_scheduler_warn(op: StaticString, detail: String):
    print(
        "[mo-lsp] level=warn method=scheduler.",
        op,
        " id=- detail=",
        detail,
        sep="",
        file=stderr,
        flush=True,
    )


@inline(.always)
def cancel_error_code(kind: UInt8) -> Int64:
    """Map cancellation reason to LSP 3.17 JSON-RPC error code."""
    if kind == CANCEL_CONTENT_MODIFIED:
        return SCHED_ERR_CONTENT_MODIFIED
    return SCHED_ERR_REQUEST_CANCELLED


def classify_method_priority(method: String) -> UInt8:
    """Assign an LSP method to one of the 6 scheduler priority levels."""
    if method == "$/cancelRequest":
        return PRIO_CANCEL
    if (
        method == "textDocument/completion"
        or method == "completionItem/resolve"
        or method == "textDocument/signatureHelp"
        or method == "textDocument/onTypeFormatting"
        or method == "textDocument/linkedEditingRange"
    ):
        return PRIO_LATENCY
    if (
        method == "textDocument/hover"
        or method == "textDocument/definition"
        or method == "textDocument/typeDefinition"
        or method == "textDocument/implementation"
        or method == "textDocument/references"
        or method == "textDocument/documentHighlight"
        or method == "textDocument/codeAction"
        or method == "textDocument/rename"
        or method == "textDocument/prepareRename"
        or method == "textDocument/inlayHint"
        or method == "inlayHint/resolve"
        or method == "textDocument/prepareCallHierarchy"
        or method == "callHierarchy/incomingCalls"
        or method == "callHierarchy/outgoingCalls"
        or method == "textDocument/prepareTypeHierarchy"
        or method == "typeHierarchy/supertypes"
        or method == "typeHierarchy/subtypes"
        or method == "textDocument/formatting"
        or method == "textDocument/rangeFormatting"
        or method == "codeLens/resolve"
    ):
        return PRIO_INTERACTIVE
    if (
        method == "textDocument/semanticTokens/range"
        or method == "textDocument/semanticTokens/full"
        or method == "textDocument/semanticTokens/full/delta"
        or method == "textDocument/documentSymbol"
        or method == "textDocument/foldingRange"
        or method == "textDocument/selectionRange"
        or method == "textDocument/codeLens"
        or method == "textDocument/documentLink"
    ):
        return PRIO_SEMANTIC
    if method == "textDocument/diagnostic":
        return PRIO_OPEN_DIAG
    if (
        method == "workspace/diagnostic"
        or method == "workspace/symbol"
        or method == "workspace/didChangeWatchedFiles"
        or method == "workspace/didChangeWorkspaceFolders"
        or method == "workspace/didChangeConfiguration"
    ):
        return PRIO_WORKSPACE
    return PRIO_INTERACTIVE


@inline(.always)
def is_latency_sensitive(priority: UInt8) -> Bool:
    """Return True if requests at `priority` skip debounce and read latest snapshot.
    """
    return priority <= PRIO_INTERACTIVE


@inline(.always)
def to_task_priority(priority: UInt8) -> TaskPriority:
    """Map scheduler priority level to `perno.TaskPriority` P-core/E-core routing.
    """
    if priority <= PRIO_INTERACTIVE:
        return TaskPriority.LATENCY
    if priority >= PRIO_WORKSPACE:
        return TaskPriority.BACKGROUND
    return TaskPriority.LATENCY


# ---------------------------------------------------------------------------
# Immutable Document Snapshots (`FrozenArc[DocSnapshot]`)
# ---------------------------------------------------------------------------


struct DocSnapshot(Copyable, Deinitable, Movable):
    """Immutable snapshot of an open document safe for lock-free reads."""

    var uri: String
    var file_id: FileId
    var version: Int64
    var rev: UInt64
    var text_arc: FrozenArc[String]
    var content_hash: UInt64

    def __init__(
        out self,
        uri: String,
        file_id: FileId,
        version: Int64,
        rev: UInt64,
        text_arc: FrozenArc[String],
        content_hash: UInt64 = UInt64(0),
    ):
        self.uri = uri
        self.file_id = file_id
        self.version = version
        self.rev = rev
        self.text_arc = text_arc
        self.content_hash = content_hash

    def __init__(
        out self,
        uri: String,
        file_id: FileId,
        version: Int64,
        rev: UInt64,
        text: String,
    ):
        self.uri = uri
        self.file_id = file_id
        self.version = version
        self.rev = rev
        self.text_arc = FrozenArc[String](text.copy())
        self.content_hash = UInt64(0)

    def __init__(out self, *, copy: Self):
        self.uri = copy.uri
        self.file_id = copy.file_id
        self.version = copy.version
        self.rev = copy.rev
        self.text_arc = copy.text_arc
        self.content_hash = copy.content_hash

    def text_ref[o: Origin, //](ref[o] self) -> ref[ImmOrigin(o)] String:
        return self.text_arc.get()

    def ensure_hash(self) -> UInt64:
        if self.content_hash != UInt64(0):
            return self.content_hash
        return fnv1a_64_str(self.text_arc.get())


struct SnapshotStore(Deinitable, not Movable, Sync):
    """Thread-safe map from URI to latest immutable `FrozenArc[DocSnapshot]`."""

    var _lock: MutPointer[SpinLock, MutUnsafeUntrackedOrigin]
    var _snaps: Dict[String, FrozenArc[DocSnapshot]]

    def __init__(out self):
        var lp = alloc(Layout[SpinLock](length=1)).unsafe_leak()

        def _mk_lock() -> SpinLock:
            return SpinLock()

        lp.unsafe_write(init_with=_mk_lock)
        self._lock = lp
        self._snaps = Dict[String, FrozenArc[DocSnapshot]]()

    def __deinit__(deinit self):
        self._lock.unsafe_deinit_pointee()
        dealloc(
            Allocation(
                unsafe_owned_ptr=self._lock,
                layout=Layout[SpinLock](length=1),
            )
        )

    def publish_arc(
        mut self,
        uri: String,
        file_id: FileId,
        version: Int64,
        rev: UInt64,
        text_arc: FrozenArc[String],
        content_hash: UInt64 = UInt64(0),
    ) -> FrozenArc[DocSnapshot]:
        var snap = FrozenArc[DocSnapshot](
            DocSnapshot(uri, file_id, version, rev, text_arc, content_hash)
        )
        self._lock[].lock()
        self._snaps[uri] = snap
        self._lock[].unlock()
        return snap

    def publish(
        mut self,
        uri: String,
        file_id: FileId,
        version: Int64,
        rev: UInt64,
        text: String,
    ) -> FrozenArc[DocSnapshot]:
        return self.publish_arc(
            uri,
            file_id,
            version,
            rev,
            FrozenArc[String](text.copy()),
            UInt64(0),
        )

    def get(self, uri: String) -> Optional[FrozenArc[DocSnapshot]]:
        self._lock[].lock()
        var found = self._snaps.find(uri)
        var out: Optional[FrozenArc[DocSnapshot]] = None
        if case .some(s) = found:
            out = Optional(s)
        self._lock[].unlock()
        return out^

    def remove(mut self, uri: String):
        var err_msg = String("")
        self._lock[].lock()
        if uri in self._snaps:
            try:
                _ = self._snaps.pop(uri)
            except err:
                err_msg = String("pop failed for ", uri, ": ", err)
        self._lock[].unlock()
        if err_msg.byte_length() > 0:
            _log_scheduler_warn("SnapshotStore.remove", err_msg)

    def uris(self) -> List[String]:
        self._lock[].lock()
        var out = List[String]()
        for kv in self._snaps.items():
            out.append(kv.key)
        self._lock[].unlock()
        return out^

    def count(self) -> Int:
        self._lock[].lock()
        var n = len(self._snaps)
        self._lock[].unlock()
        return n


# ---------------------------------------------------------------------------
# Priority Task Queue (6 strict FIFO buckets)
# ---------------------------------------------------------------------------


@fieldwise_init
struct ScheduledTask(Copyable, Movable):
    """Queued LSP task descriptor ordered by `(priority, seq)`."""

    var priority: UInt8
    var seq: UInt64
    var req_id: String
    var method: String
    var uri: String
    var version: Int64
    var cancelled: Bool

    def __init__(out self, *, copy: Self):
        self.priority = copy.priority
        self.seq = copy.seq
        self.req_id = copy.req_id
        self.method = copy.method
        self.uri = copy.uri
        self.version = copy.version
        self.cancelled = copy.cancelled


struct PriorityQueue(Copyable, Movable):
    """Deterministic 6-level priority queue with FIFO order inside each bucket.
    """

    var _q0: List[ScheduledTask]
    var _q1: List[ScheduledTask]
    var _q2: List[ScheduledTask]
    var _q3: List[ScheduledTask]
    var _q4: List[ScheduledTask]
    var _q5: List[ScheduledTask]
    var _next_seq: UInt64

    def __init__(out self):
        self._q0 = List[ScheduledTask]()
        self._q1 = List[ScheduledTask]()
        self._q2 = List[ScheduledTask]()
        self._q3 = List[ScheduledTask]()
        self._q4 = List[ScheduledTask]()
        self._q5 = List[ScheduledTask]()
        self._next_seq = UInt64(1)

    def __init__(out self, *, copy: Self):
        self._q0 = copy._q0.copy()
        self._q1 = copy._q1.copy()
        self._q2 = copy._q2.copy()
        self._q3 = copy._q3.copy()
        self._q4 = copy._q4.copy()
        self._q5 = copy._q5.copy()
        self._next_seq = copy._next_seq

    def enqueue(
        mut self,
        priority: UInt8,
        req_id: String,
        method: String,
        uri: String = "",
        version: Int64 = 0,
    ) -> UInt64:
        var p = priority if Int(priority) < PRIO_LEVEL_COUNT else PRIO_WORKSPACE
        var seq = self._next_seq
        self._next_seq += UInt64(1)
        var task = ScheduledTask(p, seq, req_id, method, uri, version, False)
        if p == PRIO_CANCEL:
            self._q0.append(task^)
        elif p == PRIO_LATENCY:
            self._q1.append(task^)
        elif p == PRIO_INTERACTIVE:
            self._q2.append(task^)
        elif p == PRIO_SEMANTIC:
            self._q3.append(task^)
        elif p == PRIO_OPEN_DIAG:
            self._q4.append(task^)
        else:
            self._q5.append(task^)
        return seq

    @staticmethod
    def _pop_front(mut q: List[ScheduledTask]) -> Optional[ScheduledTask]:
        if len(q) == 0:
            return None
        var first = q[0].copy()
        var n = len(q)
        for i in range(1, n):
            q[i - 1] = q[i].copy()
        _ = q.pop()
        return Optional(first^)

    def dequeue(mut self) -> Optional[ScheduledTask]:
        if len(self._q0) > 0:
            return Self._pop_front(self._q0)
        if len(self._q1) > 0:
            return Self._pop_front(self._q1)
        if len(self._q2) > 0:
            return Self._pop_front(self._q2)
        if len(self._q3) > 0:
            return Self._pop_front(self._q3)
        if len(self._q4) > 0:
            return Self._pop_front(self._q4)
        if len(self._q5) > 0:
            return Self._pop_front(self._q5)
        return None

    def pending_count(self) -> Int:
        return (
            len(self._q0)
            + len(self._q1)
            + len(self._q2)
            + len(self._q3)
            + len(self._q4)
            + len(self._q5)
        )

    def is_empty(self) -> Bool:
        return self.pending_count() == 0

    @staticmethod
    def _mark_cancelled_id(mut q: List[ScheduledTask], req_id: String) -> Int:
        var hits = 0
        for i in range(len(q)):
            if q[i].req_id == req_id and not q[i].cancelled:
                q[i].cancelled = True
                hits += 1
        return hits

    def cancel_by_id(mut self, req_id: String) -> Int:
        var hits = 0
        hits += Self._mark_cancelled_id(self._q1, req_id)
        hits += Self._mark_cancelled_id(self._q2, req_id)
        hits += Self._mark_cancelled_id(self._q3, req_id)
        hits += Self._mark_cancelled_id(self._q4, req_id)
        hits += Self._mark_cancelled_id(self._q5, req_id)
        return hits

    @staticmethod
    def _mark_cancelled_uri(mut q: List[ScheduledTask], uri: String) -> Int:
        var hits = 0
        for i in range(len(q)):
            if q[i].uri == uri and not q[i].cancelled:
                q[i].cancelled = True
                hits += 1
        return hits

    def cancel_stale_diags_for_uri(mut self, uri: String) -> Int:
        return Self._mark_cancelled_uri(self._q4, uri)

    @staticmethod
    def _mark_all_cancelled(mut q: List[ScheduledTask]) -> Int:
        var hits = 0
        for i in range(len(q)):
            if not q[i].cancelled:
                q[i].cancelled = True
                hits += 1
        return hits

    def cancel_all(mut self) -> Int:
        var hits = 0
        hits += Self._mark_all_cancelled(self._q1)
        hits += Self._mark_all_cancelled(self._q2)
        hits += Self._mark_all_cancelled(self._q3)
        hits += Self._mark_all_cancelled(self._q4)
        hits += Self._mark_all_cancelled(self._q5)
        return hits


# ---------------------------------------------------------------------------
# Bounded `cancelled_ids` map & `StopSource` request tracker
# ---------------------------------------------------------------------------


struct CancelledIdSet(Copyable, Movable):
    """Bounded FIFO map of cancelled request IDs cleared when requests complete.
    """

    var _kinds: Dict[String, UInt8]
    var _order: List[String]
    var _capacity: Int

    def __init__(out self, capacity: Int = DEFAULT_MAX_CANCELLED_IDS):
        self._kinds = Dict[String, UInt8]()
        self._order = List[String]()
        self._capacity = capacity if capacity > 0 else 1

    def __init__(out self, *, copy: Self):
        self._kinds = copy._kinds.copy()
        self._order = copy._order.copy()
        self._capacity = copy._capacity

    def _evict_oldest(mut self):
        while len(self._order) >= self._capacity and len(self._order) > 0:
            var oldest = self._order[0]
            var n = len(self._order)
            for i in range(1, n):
                self._order[i - 1] = self._order[i]
            _ = self._order.pop()
            if oldest in self._kinds:
                try:
                    _ = self._kinds.pop(oldest)
                except err:
                    _log_scheduler_warn(
                        "CancelledIdSet._evict_oldest",
                        String("pop failed for ", oldest, ": ", err),
                    )

    def mark(mut self, req_id: String, kind: UInt8 = CANCEL_REQUESTED):
        if req_id.byte_length() == 0:
            return
        if req_id in self._kinds:
            self._kinds[req_id] = kind
            return
        self._evict_oldest()
        self._kinds[req_id] = kind
        self._order.append(req_id)

    def get_kind(self, req_id: String) -> UInt8:
        if case .some(k) = self._kinds.find(req_id):
            return k
        return CANCEL_NONE

    def clear(mut self, req_id: String):
        if req_id not in self._kinds:
            return
        try:
            _ = self._kinds.pop(req_id)
        except err:
            _log_scheduler_warn(
                "CancelledIdSet.clear",
                String("pop failed for ", req_id, ": ", err),
            )
        var out = List[String](capacity=len(self._order))
        for i in range(len(self._order)):
            if self._order[i] != req_id:
                out.append(self._order[i])
        self._order = out^

    def count(self) -> Int:
        return len(self._kinds)


struct _PinnedStopEntry(Deinitable, not Movable):
    """Heap-pinned refcounted cancellation entry eliminating concurrent cancel/finish UAF.
    """

    var stop_src: StopSource
    var cancel_flag: ArcPointer[Atomic[UInt64]]
    var refcount: Atomic[UInt32]

    def __init__(out self):
        self.stop_src = StopSource()
        self.cancel_flag = ArcPointer(Atomic[UInt64](UInt64(0)))
        self.refcount = Atomic[UInt32](UInt32(1))


struct _ActiveReqEntry(Copyable, Movable):
    var req_id: String
    var uri: String
    var priority: UInt8
    var cancel_kind: UInt8
    var stop_ptr: MutPointer[_PinnedStopEntry, MutUnsafeUntrackedOrigin]

    def __init__(
        out self,
        req_id: String,
        uri: String,
        priority: UInt8,
        stop_ptr: MutPointer[_PinnedStopEntry, MutUnsafeUntrackedOrigin],
    ):
        self.req_id = req_id
        self.uri = uri
        self.priority = priority
        self.cancel_kind = CANCEL_NONE
        self.stop_ptr = stop_ptr

    def __init__(out self, *, copy: Self):
        self.req_id = copy.req_id
        self.uri = copy.uri
        self.priority = copy.priority
        self.cancel_kind = copy.cancel_kind
        self.stop_ptr = copy.stop_ptr


def _alloc_pinned_stop_entry() -> (
    MutPointer[_PinnedStopEntry, MutUnsafeUntrackedOrigin]
):
    var p = alloc(Layout[_PinnedStopEntry](length=1)).unsafe_leak()

    def _mk() -> _PinnedStopEntry:
        return _PinnedStopEntry()

    p.unsafe_write(init_with=_mk)
    return p


def _retain_stop_entry(
    p: MutPointer[_PinnedStopEntry, MutUnsafeUntrackedOrigin]
):
    _ = p[].refcount.fetch_add[ordering=Ordering.relaxed](UInt32(1))


def _alloc_stop_source() -> MutPointer[StopSource, MutUnsafeUntrackedOrigin]:
    var p = alloc(Layout[StopSource](length=1)).unsafe_leak()

    def _mk() -> StopSource:
        return StopSource()

    p.unsafe_write(init_with=_mk)
    return p


def _free_stop_source(p: MutPointer[StopSource, MutUnsafeUntrackedOrigin]):
    p.unsafe_deinit_pointee()
    dealloc(Allocation(unsafe_owned_ptr=p, layout=Layout[StopSource](length=1)))


def _release_stop_entry(
    p: MutPointer[_PinnedStopEntry, MutUnsafeUntrackedOrigin]
):
    if p[].refcount.fetch_sub[ordering=Ordering.acquire_release](
        UInt32(1)
    ) == UInt32(1):
        p.unsafe_deinit_pointee()
        dealloc(
            Allocation(
                unsafe_owned_ptr=p,
                layout=Layout[_PinnedStopEntry](length=1),
            )
        )


struct ActiveRequestTable(Deinitable, not Movable):
    """Tracks in-flight requests with refcounted pinned `StopSource` entries and bounded `cancelled_ids`.
    """

    var _lock: SpinLock
    var _active: Dict[String, _ActiveReqEntry]
    var _cancelled: CancelledIdSet

    def __init__(out self, max_cancelled_ids: Int = DEFAULT_MAX_CANCELLED_IDS):
        self._lock = SpinLock()
        self._active = Dict[String, _ActiveReqEntry]()
        self._cancelled = CancelledIdSet(capacity=max_cancelled_ids)

    def __deinit__(deinit self):
        for kv in self._active.items():
            _release_stop_entry(kv.value.stop_ptr)

    def begin_request(
        mut self,
        req_id: String,
        uri: String,
        priority: UInt8,
        workspace_rev: ArcPointer[Atomic[UInt64]],
        expected_rev: UInt64,
    ) -> Tuple[CancelToken, UInt8]:
        """Register a request and return `(token, pre_cancel_kind)`."""
        var dup_ptr: Optional[
            MutPointer[_PinnedStopEntry, MutUnsafeUntrackedOrigin]
        ] = None
        var dup_err = String("")
        self._lock.lock()
        var pre_kind = self._cancelled.get_kind(req_id)
        if pre_kind != CANCEL_NONE:
            self._cancelled.clear(req_id)
            self._lock.unlock()
            var dead_tok = CancelToken.new(expected_rev)
            dead_tok.cancel()
            return (dead_tok^, pre_kind)

        if req_id in self._active:
            try:
                var old = self._active.pop(req_id)
                dup_ptr = Optional(old.stop_ptr)
            except err:
                dup_err = String("pop existing failed for ", req_id, ": ", err)

        var sp = _alloc_pinned_stop_entry()
        var tok = CancelToken.from_atomics(
            workspace_rev,
            sp[].cancel_flag,
            expected_rev,
            sp[].stop_src.token(),
        )
        self._active[req_id] = _ActiveReqEntry(req_id, uri, priority, sp)
        self._lock.unlock()
        if case .some(old_p) = dup_ptr:
            _release_stop_entry(old_p)
        if dup_err.byte_length() > 0:
            _log_scheduler_warn("ActiveRequestTable.begin_request", dup_err)
        return (tok^, CANCEL_NONE)

    def cancel_request(
        mut self,
        req_id: String,
        mut worker: WorkerHandle,
        kind: UInt8 = CANCEL_REQUESTED,
    ) -> Bool:
        """Immediately trigger `StopSource.request_stop()` (after retaining ref) or record pre-dispatch cancel.
        """
        self._lock.lock()
        if req_id in self._active:
            try:
                var entry = self._active[req_id].copy()
                entry.cancel_kind = kind
                self._active[req_id] = entry.copy()
                var sp = entry.stop_ptr
                _retain_stop_entry(sp)
                self._cancelled.mark(req_id, kind)
                self._lock.unlock()
                sp[].cancel_flag[].store[ordering=Ordering.release](UInt64(1))
                _ = sp[].stop_src.request_stop(worker)
                _release_stop_entry(sp)
                return True
            except err:
                var emsg = String("cancel failed for ", req_id, ": ", err)
                self._lock.unlock()
                _log_scheduler_warn("ActiveRequestTable.cancel_request", emsg)
                return False
        self._cancelled.mark(req_id, kind)
        self._lock.unlock()
        return False

    def cancel_for_uri(
        mut self,
        uri: String,
        mut worker: WorkerHandle,
        min_priority: UInt8,
        kind: UInt8 = CANCEL_CONTENT_MODIFIED,
    ) -> Int:
        """Cancel active requests targeting `uri` at priority >= `min_priority`.
        """
        var to_stop = List[
            MutPointer[_PinnedStopEntry, MutUnsafeUntrackedOrigin]
        ]()
        var errs = List[String]()
        self._lock.lock()
        var keys = List[String]()
        for kv in self._active.items():
            if kv.value.uri == uri and kv.value.priority >= min_priority:
                keys.append(kv.key)
        for i in range(len(keys)):
            var k = keys[i]
            try:
                var entry = self._active[k].copy()
                entry.cancel_kind = kind
                self._active[k] = entry.copy()
                _retain_stop_entry(entry.stop_ptr)
                self._cancelled.mark(k, kind)
                to_stop.append(entry.stop_ptr)
            except err:
                errs.append(String("cancel_for_uri failed for ", k, ": ", err))
        self._lock.unlock()
        for i in range(len(errs)):
            _log_scheduler_warn("ActiveRequestTable.cancel_for_uri", errs[i])
        for i in range(len(to_stop)):
            var sp = to_stop[i]
            sp[].cancel_flag[].store[ordering=Ordering.release](UInt64(1))
            _ = sp[].stop_src.request_stop(worker)
            _release_stop_entry(sp)
        return len(to_stop)

    def cancel_all(
        mut self,
        mut worker: WorkerHandle,
        kind: UInt8 = CANCEL_REQUESTED,
    ) -> Int:
        """Immediately cancel every active in-flight request (e.g. on `exit`).
        """
        var to_stop = List[
            MutPointer[_PinnedStopEntry, MutUnsafeUntrackedOrigin]
        ]()
        var errs = List[String]()
        self._lock.lock()
        var keys = List[String]()
        for kv in self._active.items():
            keys.append(kv.key)
        for i in range(len(keys)):
            var k = keys[i]
            try:
                var entry = self._active[k].copy()
                entry.cancel_kind = kind
                self._active[k] = entry.copy()
                _retain_stop_entry(entry.stop_ptr)
                self._cancelled.mark(k, kind)
                to_stop.append(entry.stop_ptr)
            except err:
                errs.append(String("cancel_all failed for ", k, ": ", err))
        self._lock.unlock()
        for i in range(len(errs)):
            _log_scheduler_warn("ActiveRequestTable.cancel_all", errs[i])
        for i in range(len(to_stop)):
            var sp = to_stop[i]
            sp[].cancel_flag[].store[ordering=Ordering.release](UInt64(1))
            _ = sp[].stop_src.request_stop(worker)
            _release_stop_entry(sp)
        return len(to_stop)

    def finish_request(mut self, req_id: String) -> UInt8:
        """Release table's ref to request `_PinnedStopEntry` and clear `req_id` from `cancelled_ids`.
        """
        self._lock.lock()
        var kind = self._cancelled.get_kind(req_id)
        var old_ptr: Optional[
            MutPointer[_PinnedStopEntry, MutUnsafeUntrackedOrigin]
        ] = None
        var err_msg = String("")
        if req_id in self._active:
            try:
                var entry = self._active.pop(req_id)
                if entry.cancel_kind != CANCEL_NONE:
                    kind = entry.cancel_kind
                old_ptr = Optional(entry.stop_ptr)
            except err:
                err_msg = String("pop failed for ", req_id, ": ", err)
        self._cancelled.clear(req_id)
        self._lock.unlock()
        if err_msg.byte_length() > 0:
            _log_scheduler_warn("ActiveRequestTable.finish_request", err_msg)
        if case .some(sp) = old_ptr:
            _release_stop_entry(sp)
        return kind

    def pending_cancel_kind(mut self, req_id: String) -> UInt8:
        self._lock.lock()
        var kind = self._cancelled.get_kind(req_id)
        if kind == CANCEL_NONE:
            if case .some(entry) = self._active.find(req_id):
                kind = entry.cancel_kind
        self._lock.unlock()
        return kind

    def active_count(mut self) -> Int:
        self._lock.lock()
        var n = len(self._active)
        self._lock.unlock()
        return n

    def cancelled_count(mut self) -> Int:
        self._lock.lock()
        var n = self._cancelled.count()
        self._lock.unlock()
        return n


# ---------------------------------------------------------------------------
# Adaptive Debouncer (`75–150 ms`) & `perno.spi.TimingWheel` Coalescer
# ---------------------------------------------------------------------------


struct AdaptiveDebouncer(Copyable, Movable):
    """Computes adaptive debounce delay strictly clamped within `[min_ms, max_ms]`.
    """

    var min_ms: Int
    var max_ms: Int
    var current_ms: Int
    var last_edit_ns: UInt64
    var has_edit: Bool
    var last_diag_ms: Int

    def __init__(
        out self,
        min_ms: Int = DEFAULT_DEBOUNCE_MIN_MS,
        max_ms: Int = DEFAULT_DEBOUNCE_MAX_MS,
    ):
        var lo = min_ms if min_ms >= 0 else 0
        var hi = max_ms if max_ms >= lo else lo
        self.min_ms = lo
        self.max_ms = hi
        self.current_ms = lo
        self.last_edit_ns = UInt64(0)
        self.has_edit = False
        self.last_diag_ms = 0

    def __init__(out self, *, copy: Self):
        self.min_ms = copy.min_ms
        self.max_ms = copy.max_ms
        self.current_ms = copy.current_ms
        self.last_edit_ns = copy.last_edit_ns
        self.has_edit = copy.has_edit
        self.last_diag_ms = copy.last_diag_ms

    def _clamp(self, ms: Int) -> Int:
        if ms < self.min_ms:
            return self.min_ms
        if ms > self.max_ms:
            return self.max_ms
        return ms

    def record_diag_duration_ms(mut self, duration_ms: Int):
        var d = duration_ms if duration_ms >= 0 else 0
        self.last_diag_ms = d
        if d > 30:
            self.current_ms = self._clamp(self.min_ms + (d - 30) * 2)
        elif self.current_ms > self.min_ms:
            self.current_ms = self._clamp(self.current_ms - 15)

    def next_delay_ms(mut self, now_ns: UInt64, is_edit: Bool = True) -> Int:
        if not is_edit:
            return self.current_ms
        if self.has_edit and now_ns >= self.last_edit_ns:
            var gap_ms = Int((now_ns - self.last_edit_ns) // UInt64(1_000_000))
            if gap_ms < 80:
                self.current_ms = self._clamp(self.current_ms + 25)
            elif gap_ms > 250 and self.last_diag_ms <= 30:
                self.current_ms = self._clamp(self.current_ms - 25)
        self.last_edit_ns = now_ns
        self.has_edit = True
        return self.current_ms


struct _WheelUriEntry(Deinitable, not Movable):
    var hdr: IntrusiveOpHeader  # Offset 0 ABI overlay for TimingWheel callback
    var node: TimerNode
    var uri: String
    var pending_version: Int64
    var fired: Bool
    var fired_version: Int64
    var cancelled_edits: Int

    def __init__(out self, uri: String):
        self.hdr = IntrusiveOpHeader(OpKind.TIMEOUT, Self._on_fire)
        self.node = TimerNode()
        self.uri = uri
        self.pending_version = 0
        self.fired = False
        self.fired_version = 0
        self.cancelled_edits = 0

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
        var ep = hdr.unsafe_bitcast[Self]()
        ep[].fired = True
        ep[].fired_version = ep[].pending_version


struct WheelDebouncer(Deinitable, not Movable):
    """Per-URI debouncer backed directly by `perno.spi.TimingWheel`."""

    var _wheel: TimingWheel
    var _entries: Dict[
        String, MutPointer[_WheelUriEntry, MutUnsafeUntrackedOrigin]
    ]
    var total_coalesced: Int
    var total_fired: Int

    def __init__(out self, start_ns: UInt64 = UInt64(0)):
        self._wheel = TimingWheel(start_ns)
        self._entries = Dict[
            String, MutPointer[_WheelUriEntry, MutUnsafeUntrackedOrigin]
        ]()
        self.total_coalesced = 0
        self.total_fired = 0

    def __deinit__(deinit self):
        for kv in self._entries.items():
            var ep = kv.value
            if ep[].node.active:
                self._wheel.cancel(
                    Pointer(to=ep[].node).unsafe_origin_cast[
                        MutUnsafeUntrackedOrigin
                    ]()
                )
            ep.unsafe_deinit_pointee()
            dealloc(
                Allocation(
                    unsafe_owned_ptr=ep,
                    layout=Layout[_WheelUriEntry](length=1),
                )
            )

    def schedule(
        mut self,
        uri: String,
        version: Int64,
        debounce_ms: Int,
        now_ns: UInt64,
    ):
        """Schedule or reschedule a debounced diagnostic run for `uri`."""
        var ep: MutPointer[_WheelUriEntry, MutUnsafeUntrackedOrigin]
        if case .some(existing) = self._entries.find(uri):
            ep = existing
        else:
            ep = alloc(Layout[_WheelUriEntry](length=1)).unsafe_leak()
            var u = uri

            def _mk() {imm u} -> _WheelUriEntry:
                return _WheelUriEntry(u)

            ep.unsafe_write(init_with=_mk)
            self._entries[uri] = ep

        if ep[].node.active:
            ep[].cancelled_edits += 1
            self.total_coalesced += 1
        ep[].pending_version = version
        ep[].fired = False

        var delay_ns = Duration.ms(debounce_ms).as_ns()
        var tn_p = Pointer(to=ep[].node).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var hdr_p = Pointer(to=ep[].hdr).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        self._wheel.insert(tn_p, hdr_p, delay_ns, now_ns)

    def cancel_uri(mut self, uri: String) -> Bool:
        if case .some(ep) = self._entries.find(uri):
            if ep[].node.active:
                self._wheel.cancel(
                    Pointer(to=ep[].node).unsafe_origin_cast[
                        MutUnsafeUntrackedOrigin
                    ]()
                )
                ep[].cancelled_edits += 1
                self.total_coalesced += 1
                return True
        return False

    def advance(
        mut self, now_ns: UInt64, mut worker: WorkerHandle
    ) -> List[Tuple[String, Int64]]:
        """Advance wheel to `now_ns` and collect all fired `(uri, version)` pairs.
        """
        _ = self._wheel.advance(now_ns, worker)
        var ready = List[Tuple[String, Int64]]()
        for kv in self._entries.items():
            var ep = kv.value
            if ep[].fired:
                ep[].fired = False
                self.total_fired += 1
                ready.append((ep[].uri, ep[].fired_version))
        return ready^

    def active_count(self) -> Int:
        return self._wheel.active_count()


# ---------------------------------------------------------------------------
# `SimProactor`-testable deterministic async harnesses
# ---------------------------------------------------------------------------


@fieldwise_init
struct DebounceRunStats(Copyable, Movable):
    var diag_runs: Int
    var last_diag_version: Int
    var cancelled_edits: Int


@fieldwise_init
struct CancelRaceResult(Copyable, Movable):
    var cancelled: Bool
    var error_code: Int64
    var completed: Bool


def sim_run_debounce_burst(
    mut io: FiberIo[SimProactor],
    edit_gaps_ms: List[Int],
    debounce_ms: Int,
) raises -> DebounceRunStats:
    """Coalesce a burst of edits using `StopSource` + `TimeoutStopGuard`.

    Treats `(timed_out and outer_stopped)` boundary ties as superseded/cancelled
    per S0 findings so stale diagnostics can never leak out.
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

    var sources = List[MutPointer[StopSource, MutUnsafeUntrackedOrigin]]()
    var grp = IoGroup[FiberIo[SimProactor]]()

    for i in range(len(edit_gaps_ms)):
        var gap = edit_gaps_ms[i]
        if gap > 0:
            io.sleep(Duration.ms(gap))
        var version = i + 1

        if case .some(prev_src) = as_p[]:
            _ = prev_src[].request_stop(io.worker())

        var src_ptr = _alloc_stop_source()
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
            if not tg.arm(wio.worker(), Duration.ms(j_deb), j_src[].token()):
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
                j_ce[] += 1

        grp.spawn(
            io,
            (src_ptr, version, debounce_ms, dr_p, lv_p, ce_p),
            _debounced_job,
        )

    grp^.wait_all_raising(io)
    _pin_keep_alive(dr_p.unsafe_bitcast[NoneType]())
    _pin_keep_alive(lv_p.unsafe_bitcast[NoneType]())
    _pin_keep_alive(ce_p.unsafe_bitcast[NoneType]())
    for i in range(len(sources)):
        _free_stop_source(sources[i])
    return DebounceRunStats(diag_runs, last_diag_ver, cancelled_edits)


def sim_run_cancel_race(
    mut io: FiberIo[SimProactor],
    cancel_delay_ms: Int,
    work_duration_ms: Int,
    content_modified: Bool = False,
) raises -> CancelRaceResult:
    """Deterministically race a cancellable LSP request against `$/cancelRequest`.
    """
    var table = ActiveRequestTable()
    var tp = Pointer(to=table).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    var wrev = ArcPointer(Atomic[UInt64](UInt64(1)))
    var req_id = String("race-req-1")
    var pair = table.begin_request(
        req_id, String("file:///race.mojo"), PRIO_INTERACTIVE, wrev, UInt64(1)
    )
    var tok = pair[0].copy()
    var cancel_kind = (
        CANCEL_CONTENT_MODIFIED if content_modified else CANCEL_REQUESTED
    )

    var result = CancelRaceResult(False, 0, False)
    var rp = Pointer(to=result).unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    var grp = IoGroup[FiberIo[SimProactor]]()

    def _work_fiber(
        mut wio: FiberIo[SimProactor],
        var args: Tuple[
            StopToken,
            Int,
            MutPointer[CancelRaceResult, MutUnsafeUntrackedOrigin],
        ],
    ) raises:
        var stop_tok = args[0].copy()
        var dur = args[1]
        var res_p = args[2]
        var stopped = False
        try:
            _ = wio.async_op(
                WithStopToken(SleepSender(Duration.ms(dur)), stop_tok)
            )
        except err:
            stopped = err == IoError.STOPPED
        if stopped or stop_tok.stop_requested():
            res_p[].cancelled = True
            res_p[].completed = False
        else:
            res_p[].cancelled = False
            res_p[].completed = True

    def _cancel_fiber(
        mut cio: FiberIo[SimProactor],
        var args: Tuple[
            MutPointer[ActiveRequestTable, MutUnsafeUntrackedOrigin],
            String,
            Int,
            UInt8,
        ],
    ) raises:
        var tbl_p = args[0]
        var cid = args[1]
        var delay = args[2]
        var ckind = args[3]
        if delay > 0:
            cio.sleep(Duration.ms(delay))
        _ = tbl_p[].cancel_request(cid, cio.worker(), ckind)

    grp.spawn(io, (tok.stop_token(), work_duration_ms, rp), _work_fiber)
    grp.spawn(io, (tp, req_id, cancel_delay_ms, cancel_kind), _cancel_fiber)
    grp^.wait_all_raising(io)

    _pin_keep_alive(tp.unsafe_bitcast[NoneType]())
    _pin_keep_alive(rp.unsafe_bitcast[NoneType]())
    var final_kind = table.finish_request(req_id)
    if result.cancelled or final_kind != CANCEL_NONE:
        var k = final_kind if final_kind != CANCEL_NONE else cancel_kind
        result.cancelled = True
        result.error_code = cancel_error_code(k)
    return result.copy()


def sim_run_priority_dispatch(
    mut io: FiberIo[SimProactor],
    mut pq: PriorityQueue,
) raises -> List[String]:
    """Drain queued LSP tasks in strict priority order inside `SimProactor`."""
    var order = List[String]()
    while not pq.is_empty():
        if case .some(task) = pq.dequeue():
            io.yield_now()
            if task.priority == PRIO_CANCEL:
                _ = pq.cancel_by_id(task.req_id)
                order.append(String("CANCEL:", task.req_id))
            elif task.cancelled:
                order.append(String("SKIP:", task.req_id))
            else:
                order.append(task.req_id)
    return order^


# ---------------------------------------------------------------------------
# Live `perno` `Runtime[NoopProactor]` LSP Scheduler
# ---------------------------------------------------------------------------


struct LspScheduler(Deinitable, not Movable):
    """Owns the long-lived hybrid `perno` `Runtime` and coordinates LSP tasks.
    """

    var _rt: Optional[
        MutPointer[Runtime[NoopProactor], MutUnsafeUntrackedOrigin]
    ]
    var _started: Bool
    var snapshots: SnapshotStore
    var requests: ActiveRequestTable
    var queue: PriorityQueue
    var debouncer: AdaptiveDebouncer
    var wheel: WheelDebouncer
    var workspace_rev: ArcPointer[Atomic[UInt64]]
    var clock: CalibratedClock

    def __init__(
        out self,
        num_p_shards: Int = 2,
        num_e_workers: Int = 2,
        debounce_min_ms: Int = DEFAULT_DEBOUNCE_MIN_MS,
        debounce_max_ms: Int = DEFAULT_DEBOUNCE_MAX_MS,
        max_cancelled_ids: Int = DEFAULT_MAX_CANCELLED_IDS,
    ):
        var rt_ptr = alloc(
            Layout[Runtime[NoopProactor]](length=1)
        ).unsafe_leak()
        var p_cnt = num_p_shards if num_p_shards > 0 else 1
        var e_cnt = num_e_workers if num_e_workers >= 0 else 0

        def _mk_rt() {imm p_cnt, imm e_cnt} -> Runtime[NoopProactor]:
            return Runtime[NoopProactor](
                RuntimeConfig(
                    num_p_shards=p_cnt,
                    num_e_workers=e_cnt,
                    enable_ecore_offload=(e_cnt > 0),
                )
            )

        rt_ptr.unsafe_write(init_with=_mk_rt)
        self._rt = Optional(rt_ptr)
        self._started = False
        self.snapshots = SnapshotStore()
        self.requests = ActiveRequestTable(max_cancelled_ids=max_cancelled_ids)
        self.queue = PriorityQueue()
        self.debouncer = AdaptiveDebouncer(debounce_min_ms, debounce_max_ms)
        self.clock = CalibratedClock()
        self.wheel = WheelDebouncer(self.clock.now_ns())
        self.workspace_rev = ArcPointer(Atomic[UInt64](UInt64(0)))

    def __deinit__(deinit self):
        if case .some(rt_ptr) = self._rt:
            if self._started:
                rt_ptr[].shutdown()
            rt_ptr.unsafe_deinit_pointee()
            dealloc(
                Allocation(
                    unsafe_owned_ptr=rt_ptr,
                    layout=Layout[Runtime[NoopProactor]](length=1),
                )
            )

    def start(mut self) raises:
        if self._started:
            return
        if case .some(rt_ptr) = self._rt:
            rt_ptr[].start()
            self._started = True

    def shutdown(mut self):
        if not self._started:
            return
        if case .some(rt_ptr) = self._rt:
            rt_ptr[].shutdown()
            self._started = False

    def now_ns(self) -> UInt64:
        return self.clock.now_ns()

    def current_rev(self) -> UInt64:
        return self.workspace_rev.ptr()[].load[ordering=Ordering.acquire]()

    def bump_rev(mut self) -> UInt64:
        return self.workspace_rev[].fetch_add[
            ordering=Ordering.acquire_release
        ](UInt64(1)) + UInt64(1)

    def publish_snapshot_arc(
        mut self,
        uri: String,
        file_id: FileId,
        version: Int64,
        text_arc: FrozenArc[String],
    ) -> FrozenArc[DocSnapshot]:
        """Publish a zero-copy immutable document snapshot and cancel stale diag work.
        """
        var rev = self.bump_rev()
        var wh = WorkerHandle.standalone()
        _ = self.requests.cancel_for_uri(
            uri, wh, PRIO_OPEN_DIAG, CANCEL_CONTENT_MODIFIED
        )
        _ = self.queue.cancel_stale_diags_for_uri(uri)
        return self.snapshots.publish_arc(
            uri, file_id, version, rev, text_arc, UInt64(0)
        )

    def publish_snapshot(
        mut self,
        uri: String,
        file_id: FileId,
        version: Int64,
        text: String,
    ) -> FrozenArc[DocSnapshot]:
        """Publish a new immutable document snapshot and cancel stale diag work.
        """
        return self.publish_snapshot_arc(
            uri, file_id, version, FrozenArc[String](text.copy())
        )

    def latest_snapshot(self, uri: String) -> Optional[FrozenArc[DocSnapshot]]:
        return self.snapshots.get(uri)

    def remove_snapshot(mut self, uri: String):
        _ = self.wheel.cancel_uri(uri)
        self.snapshots.remove(uri)

    def begin_request(
        mut self,
        req_id: String,
        uri: String,
        method: String,
    ) -> Tuple[CancelToken, UInt8, UInt8]:
        """Register request and return `(cancel_token, pre_cancel_kind, priority)`.
        """
        var prio = classify_method_priority(method)
        var pair = self.requests.begin_request(
            req_id, uri, prio, self.workspace_rev, self.current_rev()
        )
        return (pair[0].copy(), pair[1], prio)

    def finish_request(mut self, req_id: String) -> UInt8:
        return self.requests.finish_request(req_id)

    def submit_cancel(
        mut self,
        req_id: String,
        kind: UInt8 = CANCEL_REQUESTED,
    ) -> Bool:
        """Immediately stop an active request and mark queued work cancelled."""
        var wh = WorkerHandle.standalone()
        var stopped = self.requests.cancel_request(req_id, wh, kind)
        _ = self.queue.cancel_by_id(req_id)
        return stopped

    def cancel_all(mut self, kind: UInt8 = CANCEL_REQUESTED) -> Int:
        """Immediately cancel all active in-flight requests and queued tasks."""
        var wh = WorkerHandle.standalone()
        var stopped = self.requests.cancel_all(wh, kind)
        _ = self.queue.cancel_all()
        return stopped

    def pending_cancel_kind(mut self, req_id: String) -> UInt8:
        return self.requests.pending_cancel_kind(req_id)

    def schedule_diag_debounce(
        mut self, uri: String, version: Int64, now_ns: UInt64 = UInt64(0)
    ) -> Int:
        var t = now_ns if now_ns != UInt64(0) else self.clock.now_ns()
        var delay_ms = self.debouncer.next_delay_ms(t, is_edit=True)
        self.wheel.schedule(uri, version, delay_ms, t)
        return delay_ms

    def poll_debounced_diags(
        mut self, now_ns: UInt64 = UInt64(0)
    ) -> List[Tuple[String, Int64]]:
        var t = now_ns if now_ns != UInt64(0) else self.clock.now_ns()
        var wh = WorkerHandle.standalone()
        return self.wheel.advance(t, wh)

    def record_diag_duration_ms(mut self, duration_ms: Int):
        self.debouncer.record_diag_duration_ms(duration_ms)

    def submit_ecore_offload(
        mut self,
        op: MutPointer[IntrusiveOpHeader, MutUnsafeUntrackedOrigin],
    ):
        """Offload an intrusive workspace indexing/diagnostic op onto E-cores.
        """
        if case .some(rt_ptr) = self._rt:
            rt_ptr[].submit_ecore_offload(op)

    def run_latency[
        R: Movable & Deinitable,
        F: def(mut ComputeCtx) raises -> R,
    ](mut self, func: F, shard_idx: Int = 0) raises -> R:
        """Run interactive work on a P-core shard with `poll_io_on_heartbeat=True`.
        """
        if case .some(rt_ptr) = self._rt:
            return rt_ptr[].compute_with_priority(
                TaskPriority.LATENCY,
                func,
                shard_idx=shard_idx,
                poll_io_on_heartbeat=True,
            )
        raise Error("LspScheduler runtime not initialized")

    def run_background[
        R: Movable & Deinitable,
        F: def(mut ComputeCtx) raises -> R,
    ](mut self, func: F, shard_idx: Int = 0) raises -> R:
        """Run workspace/diagnostic work on E-cores (`submit_ecore_offload`)."""
        if case .some(rt_ptr) = self._rt:
            return rt_ptr[].compute_with_priority(
                TaskPriority.BACKGROUND,
                func,
                shard_idx=shard_idx,
                poll_io_on_heartbeat=True,
            )
        raise Error("LspScheduler runtime not initialized")
