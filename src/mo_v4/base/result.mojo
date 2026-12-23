"""Three-state analysis results (`KNOWN`, `FAILED`, `INDETERMINATE`) for cascade-free diagnostics."""

from std.collections import Optional

from mo_v4.base.ids import DiagId


@fieldwise_init
struct IndeterminateReason(
    Equatable, Hashable, TrivialRegisterPassable, Writable
):
    """Explicit reason why an analysis query could not reach a definite answer."""

    var code: UInt8

    comptime NONE = Self(0)
    comptime SYMBOLIC_PARAM = Self(1)
    comptime FUEL_EXHAUSTED = Self(2)
    comptime CYCLE = Self(3)
    comptime UNRESOLVED_IMPORT = Self(4)
    comptime UPSTREAM_ERROR = Self(5)
    comptime UNSUPPORTED_OP = Self(6)
    comptime CANCELLED = Self(7)

    @always_inline
    def is_none(self) -> Bool:
        return self.code == 0

    def as_str(self) -> StaticString:
        if self.code == 0:
            return "none"
        if self.code == 1:
            return "symbolic_param"
        if self.code == 2:
            return "fuel_exhausted"
        if self.code == 3:
            return "cycle"
        if self.code == 4:
            return "unresolved_import"
        if self.code == 5:
            return "upstream_error"
        if self.code == 6:
            return "unsupported_op"
        if self.code == 7:
            return "cancelled"
        return "unknown"

    def write_to(self, mut writer: Some[Writer]):
        writer.write(self.as_str())


@fieldwise_init
struct AnalysisStatus(Equatable, Hashable, TrivialRegisterPassable, Writable):
    """Outcome discriminant for `AnalysisResult[T]`."""

    var code: UInt8

    comptime KNOWN = Self(0)
    comptime FAILED = Self(1)
    comptime INDETERMINATE = Self(2)

    def as_str(self) -> StaticString:
        if self.code == 0:
            return "known"
        if self.code == 1:
            return "failed"
        if self.code == 2:
            return "indeterminate"
        return "unknown"

    def write_to(self, mut writer: Some[Writer]):
        writer.write(self.as_str())


struct AnalysisResult[T: Copyable & Deinitable](Copyable):
    """Tri-state query outcome separating hard errors from indeterminate propagation."""

    var status: AnalysisStatus
    var value: Optional[Self.T]
    var diag_id: DiagId
    var reason: IndeterminateReason

    def __init__(
        out self,
        status: AnalysisStatus,
        var value: Optional[Self.T],
        diag_id: DiagId,
        reason: IndeterminateReason,
    ):
        self.status = status
        self.value = value^
        self.diag_id = diag_id
        self.reason = reason

    @staticmethod
    def known(var val: Self.T) -> Self:
        """Construct a definite `KNOWN` result containing `val`."""
        return Self(
            AnalysisStatus.KNOWN,
            Optional[Self.T](val^),
            DiagId.INVALID,
            IndeterminateReason.NONE,
        )

    @staticmethod
    def failed(diag_id: DiagId) -> Self:
        """Construct a `FAILED` result anchored to its primary diagnostic ID."""
        return Self(
            AnalysisStatus.FAILED,
            None,
            diag_id,
            IndeterminateReason.NONE,
        )

    @staticmethod
    def indeterminate(
        reason: IndeterminateReason,
        diag_id: DiagId = DiagId.INVALID,
    ) -> Self:
        """Construct an `INDETERMINATE` result that suppresses downstream cascades."""
        return Self(
            AnalysisStatus.INDETERMINATE,
            None,
            diag_id,
            reason,
        )

    @always_inline
    def is_known(self) -> Bool:
        return self.status == AnalysisStatus.KNOWN

    @always_inline
    def is_failed(self) -> Bool:
        return self.status == AnalysisStatus.FAILED

    @always_inline
    def is_indeterminate(self) -> Bool:
        return self.status == AnalysisStatus.INDETERMINATE

    def unwrap(self) raises -> Self.T:
        """Return a copy of the contained value when `KNOWN`, otherwise raise."""
        if self.is_known():
            if case .some(ref v) = self.value:
                return v.copy()
        raise Error(
            t"AnalysisResult.unwrap() on status={self.status}"
            t" reason={self.reason} diag_id={self.diag_id.raw}"
        )
