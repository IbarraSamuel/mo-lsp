"""Thread-safe immutable sharing (`FrozenArc[T]`) and cooperative cancellation (`CancelToken`).

Bridges `perno.core.stop.StopToken` with an atomic workspace revision counter
and per-request cancellation flag.
"""

from std.atomic import Atomic, Ordering
from std.collections import Optional
from std.memory import ArcPointer

from perno.core.stop import StopToken
from perno.spi import Send, Sync


struct FrozenArc[T: Deinitable & Movable](
    ImplicitlyCopyable, RegisterPassable, Send, Sync
):
    """Immutable reference-counted wrapper around `ArcPointer[T]`.

    Exposes strictly read-only `ImmPointer` / `ImmOrigin` accessors (hiding
    `ArcPointer.__getitem__`'s mutable reference) with zero `Untracked` or
    `AnyOrigin` escapes, and conforms to `perno.spi.{Send,Sync}` for direct
    transfer over `OneshotChannel` and sharing across `ComputePool` threads.

    Safety contract: callers must not mutate `T` through interior mutability
    after wrapping it in `FrozenArc[T]`.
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


struct CancelToken(Copyable, Equatable, Movable, Send, Sync):
    """Cooperative cancellation token bridging `perno.StopToken` and atomic workspace revision.

    - `CancelToken.none()` is a zero-allocation, zero-overhead default for batch
      CLI runs (`enabled == False`, `is_cancelled()` immediately returns `False`).
    - Active tokens may observe any combination of:
      1. A `perno.core.stop.StopToken` (from a `StopSource` whose lifetime must
         outlive every derived `CancelToken`).
      2. A shared per-request atomic cancellation flag (`cancel()`).
      3. A shared atomic workspace revision counter (`bump_rev()`).
    """

    var _workspace_rev: Optional[ArcPointer[Atomic[UInt64]]]
    var _request_cancelled: Optional[ArcPointer[Atomic[UInt64]]]
    var _stop_token: StopToken
    var expected_rev: UInt64
    var enabled: Bool

    def __init__(out self):
        self._workspace_rev = None
        self._request_cancelled = None
        self._stop_token = StopToken()
        self.expected_rev = UInt64(0)
        self.enabled = False

    def __init__(
        out self,
        workspace_rev: Optional[ArcPointer[Atomic[UInt64]]],
        request_cancelled: Optional[ArcPointer[Atomic[UInt64]]],
        expected_rev: UInt64,
        enabled: Bool,
        stop_token: StopToken = StopToken(),
    ):
        self._workspace_rev = workspace_rev
        self._request_cancelled = request_cancelled
        self._stop_token = stop_token.copy()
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
    def new(initial_rev: UInt64 = UInt64(0)) -> Self:
        """Create a fresh active `CancelToken` with its own revision and request flag.
        """
        return Self(
            workspace_rev=ArcPointer(Atomic[UInt64](initial_rev)),
            request_cancelled=ArcPointer(Atomic[UInt64](UInt64(0))),
            expected_rev=initial_rev,
            enabled=True,
        )

    @staticmethod
    def from_stop_token(stop_token: StopToken) -> Self:
        """Create a cancellation token observing a `perno` `StopToken`."""
        return Self(
            workspace_rev=None,
            request_cancelled=None,
            expected_rev=UInt64(0),
            enabled=stop_token.stop_possible(),
            stop_token=stop_token,
        )

    @staticmethod
    def from_stop_and_rev(
        stop_token: StopToken,
        workspace_rev: ArcPointer[Atomic[UInt64]],
        expected_rev: UInt64,
    ) -> Self:
        """Create a token observing both a `perno` `StopToken` and workspace revision.
        """
        return Self(
            workspace_rev=workspace_rev,
            request_cancelled=ArcPointer(Atomic[UInt64](UInt64(0))),
            expected_rev=expected_rev,
            enabled=True,
            stop_token=stop_token,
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
            request_cancelled=ArcPointer(Atomic[UInt64](UInt64(0))),
            expected_rev=expected_rev,
            enabled=True,
        )

    @staticmethod
    def from_atomics(
        workspace_rev: ArcPointer[Atomic[UInt64]],
        request_cancelled: ArcPointer[Atomic[UInt64]],
        expected_rev: UInt64,
        stop_token: StopToken = StopToken(),
    ) -> Self:
        """Create an active token from explicit shared atomics and optional `StopToken`.
        """
        return Self(
            workspace_rev=workspace_rev,
            request_cancelled=request_cancelled,
            expected_rev=expected_rev,
            enabled=True,
            stop_token=stop_token,
        )

    @inline(.always)
    def is_cancelled(self) -> Bool:
        """Return True iff stopped via `StopToken`, explicit cancel, or revision bump.
        """
        if not self.enabled:
            return False
        if self._stop_token.stop_requested():
            return True
        if case .some(req) = self._request_cancelled:
            if req.ptr()[].load[ordering=Ordering.acquire]() != 0:
                return True
        if case .some(wrev) = self._workspace_rev:
            if (
                wrev.ptr()[].load[ordering=Ordering.acquire]()
                != self.expected_rev
            ):
                return True
        return False

    def is_request_cancelled(self) -> Bool:
        """Return True iff explicit per-request cancellation or `StopToken` fired.
        """
        if not self.enabled:
            return False
        if self._stop_token.stop_requested():
            return True
        if case .some(req) = self._request_cancelled:
            return req.ptr()[].load[ordering=Ordering.acquire]() != 0
        return False

    def stop_token(self) -> StopToken:
        """Return a copy of the underlying `perno` `StopToken`."""
        return self._stop_token.copy()

    def with_stop_token(self, stop_token: StopToken) -> Self:
        """Return a copy of this token additionally observing `stop_token`."""
        var active = self.enabled or stop_token.stop_possible()
        return Self(
            workspace_rev=self._workspace_rev,
            request_cancelled=self._request_cancelled,
            expected_rev=self.expected_rev,
            enabled=active,
            stop_token=stop_token,
        )

    def cancel(self):
        """Mark this request as cancelled (visible immediately to all cloned tokens).
        """
        if not self.enabled:
            return
        if case .some(req) = self._request_cancelled:
            req[].store[ordering=Ordering.release](UInt64(1))

    def cancel_request(self):
        """Alias for `cancel()`."""
        self.cancel()

    def bump_rev(self) -> UInt64:
        """Atomically increment the shared workspace revision, cancelling stale tokens.
        """
        if not self.enabled:
            return self.expected_rev
        if case .some(wrev) = self._workspace_rev:
            return wrev[].fetch_add[ordering=Ordering.acquire_release](
                UInt64(1)
            ) + UInt64(1)
        return self.expected_rev

    def current_rev(self) -> UInt64:
        """Read the current workspace revision."""
        if not self.enabled:
            return self.expected_rev
        if case .some(wrev) = self._workspace_rev:
            return wrev.ptr()[].load[ordering=Ordering.acquire]()
        return self.expected_rev

    def child_for_request(self) -> Self:
        """Spawn a per-request token pinned to the current workspace revision.
        """
        if not self.enabled:
            return Self.none()
        if case .some(wrev) = self._workspace_rev:
            var cur = wrev.ptr()[].load[ordering=Ordering.acquire]()
            return Self.from_stop_and_rev(self._stop_token, wrev, cur)
        if self._stop_token.stop_possible():
            return Self.from_stop_token(self._stop_token)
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
        var r_same = False
        if case .some(lr) = self._request_cancelled:
            if case .some(rr) = rhs._request_cancelled:
                r_same = lr is rr
        else:
            if not rhs._request_cancelled:
                r_same = True
        if not r_same:
            return False
        if case .some(ls) = self._stop_token._state:
            if case .some(rs) = rhs._stop_token._state:
                return Int(ls) == Int(rs)
            return False
        return not rhs._stop_token._state
