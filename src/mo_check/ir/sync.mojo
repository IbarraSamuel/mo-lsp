"""L0 thread-safe immutable sharing (`FrozenArc[T]`) and cooperative cancellation (`CancelToken`).

Lives in L0 `ir/` so both `syntax/` (L1b) and `vfs/` (L2) can share `CancelToken`
and `FrozenArc[T]` without introducing any inter-layer dependency cycle.
"""

from std.atomic import Atomic, Ordering
from std.collections import Optional
from std.memory import ArcPointer


struct FrozenArc[T: Deinitable & Movable](ImplicitlyCopyable, RegisterPassable):
    """Immutable reference-counted wrapper around `ArcPointer[T]`.

    Exposes strictly read-only `ImmPointer` / `ImmOrigin` accessors (hiding
    `ArcPointer.__getitem__`'s mutable reference) with zero `Untracked` or
    `AnyOrigin` escapes.
    """

    var _arc: ArcPointer[Self.T]

    def __init__(out self, var value: Self.T):
        self._arc = ArcPointer(value^)

    def ptr[o: Origin, //](ref[o] self) -> ImmPointer[Self.T, ImmOrigin(o)]:
        """Return an immutable pointer tied to `self`'s origin."""
        return self._arc.ptr()

    def get[o: Origin, //](ref[o] self) -> ref[ImmOrigin(o)] Self.T:
        """Return an immutable reference tied to `self`'s origin."""
        return self._arc.ptr()[]

    def strong_count(self) -> UInt64:
        """Return the current strong reference count."""
        return self._arc.count()

    def __is__(self, rhs: Self) -> Bool:
        """Return True iff both `FrozenArc`s share the same allocation."""
        return self._arc is rhs._arc


struct CancelToken(Copyable, Equatable, ImplicitlyCopyable, Movable):
    """Cooperative cancellation token backed by atomic workspace revision and request flag.

    - `CancelToken.none()` is a zero-allocation, zero-overhead default for batch CLI calls
      (`enabled == False`, `is_cancelled()` immediately returns `False`).
    - Active tokens (`CancelToken.new()` / `from_workspace_rev`) wrap shared
      `ArcPointer[Atomic[UInt64]]` cells so either an explicit `cancel()` or a
      workspace edit (`bump_rev()`) immediately cancels in-flight work.
    """

    var _workspace_rev: Optional[ArcPointer[Atomic[UInt64]]]
    var _request_cancelled: Optional[ArcPointer[Atomic[UInt64]]]
    var expected_rev: UInt64
    var enabled: Bool

    def __init__(out self):
        self._workspace_rev = None
        self._request_cancelled = None
        self.expected_rev = 0
        self.enabled = False

    def __init__(
        out self,
        workspace_rev: Optional[ArcPointer[Atomic[UInt64]]],
        request_cancelled: Optional[ArcPointer[Atomic[UInt64]]],
        expected_rev: UInt64,
        enabled: Bool,
    ):
        self._workspace_rev = workspace_rev
        self._request_cancelled = request_cancelled
        self.expected_rev = expected_rev
        self.enabled = enabled

    @staticmethod
    def none() -> Self:
        """Return a lightweight non-cancellable token with zero heap allocations.
        """
        return Self()

    @staticmethod
    def never() -> Self:
        """Alias for `CancelToken.none()`."""
        return Self()

    @staticmethod
    def new(initial_rev: UInt64 = 0) -> Self:
        """Create a fresh active `CancelToken` with its own workspace revision and request flag.
        """
        return Self(
            workspace_rev=ArcPointer(Atomic[UInt64](initial_rev)),
            request_cancelled=ArcPointer(Atomic[UInt64](0)),
            expected_rev=initial_rev,
            enabled=True,
        )

    @staticmethod
    def from_workspace_rev(
        workspace_rev: ArcPointer[Atomic[UInt64]],
        expected_rev: UInt64,
    ) -> Self:
        """Create a per-request token bound to a shared workspace revision counter.
        """
        return Self(
            workspace_rev=workspace_rev,
            request_cancelled=ArcPointer(Atomic[UInt64](0)),
            expected_rev=expected_rev,
            enabled=True,
        )

    @staticmethod
    def from_atomics(
        workspace_rev: ArcPointer[Atomic[UInt64]],
        request_cancelled: ArcPointer[Atomic[UInt64]],
        expected_rev: UInt64,
    ) -> Self:
        """Create an active token from explicit shared revision and cancellation atomics.
        """
        return Self(
            workspace_rev=workspace_rev,
            request_cancelled=request_cancelled,
            expected_rev=expected_rev,
            enabled=True,
        )

    @inline(.always)
    def is_cancelled(self) -> Bool:
        """Return True iff this request was cancelled or the workspace revision advanced.
        """
        if not self.enabled:
            return False
        if case .some(req) = self._request_cancelled:
            if req.ptr()[].load[ordering=Ordering.relaxed]() != 0:
                return True
        if case .some(wrev) = self._workspace_rev:
            if (
                wrev.ptr()[].load[ordering=Ordering.relaxed]()
                != self.expected_rev
            ):
                return True
        return False

    def is_request_cancelled(self) -> Bool:
        """Return True iff explicit per-request cancellation was triggered."""
        if not self.enabled:
            return False
        if case .some(req) = self._request_cancelled:
            return req.ptr()[].load[ordering=Ordering.relaxed]() != 0
        return False

    def cancel(self):
        """Mark this request as cancelled (visible immediately to all cloned tokens).
        """
        if not self.enabled:
            return
        if case .some(req) = self._request_cancelled:
            req[].store[ordering=Ordering.release](1)

    def cancel_request(self):
        """Alias for `cancel()`."""
        self.cancel()

    def bump_rev(self) -> UInt64:
        """Atomically increment the shared workspace revision, cancelling stale tokens.
        """
        if not self.enabled:
            return self.expected_rev
        if case .some(wrev) = self._workspace_rev:
            return wrev[].fetch_add[ordering=Ordering.acquire_release](1) + 1
        return self.expected_rev

    def current_rev(self) -> UInt64:
        """Read the current workspace revision."""
        if not self.enabled:
            return self.expected_rev
        if case .some(wrev) = self._workspace_rev:
            return wrev.ptr()[].load[ordering=Ordering.acquire]()
        return self.expected_rev

    def child_for_request(self) -> Self:
        """Spawn a new per-request token sharing the same workspace revision counter
        pinned to its current revision.
        """
        if not self.enabled:
            return Self.none()
        if case .some(wrev) = self._workspace_rev:
            var cur = wrev.ptr()[].load[ordering=Ordering.acquire]()
            return Self.from_workspace_rev(wrev, cur)
        return Self.new(self.expected_rev)

    def __eq__(self, rhs: Self) -> Bool:
        if self.enabled != rhs.enabled or self.expected_rev != rhs.expected_rev:
            return False
        var w_same = False
        if case .some(lw) = self._workspace_rev:
            if case .some(rw) = rhs._workspace_rev:
                w_same = lw is rw
        else:
            if not rhs._workspace_rev:
                w_same = True
        if not w_same:
            return False
        if case .some(lr) = self._request_cancelled:
            if case .some(rr) = rhs._request_cancelled:
                return lr is rr
            return False
        return not rhs._request_cancelled
