"""Zero-dependency lightweight unit test harness for mo-lsp.

Avoids importing `std.testing` (which pulls in `std.python`, `std.math`,
`std.reflection`, ANSI diffing, and `TestSuite` reflection discovery),
cutting per-suite compile wall time and peak RSS while supporting explicit
registration and runtime `--filter` selection.
"""

from std.sys import argv, stderr


def assert_true[
    T: Boolable, //
](val: T, msg: String = "condition was unexpectedly False") raises:
    """Asserts that `val` is truthy."""
    if not val:
        raise Error(t"AssertionError: {msg}")


def assert_false[
    T: Boolable, //
](val: T, msg: String = "condition was unexpectedly True") raises:
    """Asserts that `val` is falsy."""
    if val:
        raise Error(t"AssertionError: {msg}")


def assert_equal[
    T: Equatable & Writable, //
](lhs: T, rhs: T, msg: String = "") raises:
    """Asserts that `lhs == rhs`."""
    if lhs != rhs:
        if msg.byte_length() > 0:
            raise Error(t"AssertionError: {lhs} != {rhs} ({msg})")
        raise Error(t"AssertionError: {lhs} != {rhs}")


def assert_equal[
    T: Equatable & Writable, //
](lhs: Optional[T], rhs: T, msg: String = "") raises:
    """Asserts that `lhs` holds a value equal to `rhs`."""
    if case .some(value) = lhs:
        if value == rhs:
            return
    if msg.byte_length() > 0:
        raise Error(t"AssertionError: {lhs} != {rhs} ({msg})")
    raise Error(t"AssertionError: {lhs} != {rhs}")


def assert_equal(lhs: StringSpan, rhs: StringSpan, msg: String = "") raises:
    """Asserts that two `StringSpan` values are equal."""
    if lhs != rhs:
        if msg.byte_length() > 0:
            raise Error(t"AssertionError: {lhs} != {rhs} ({msg})")
        raise Error(t"AssertionError: {lhs} != {rhs}")


def assert_equal[
    T: Equatable & Writable
](lhs: ImmSpan[T, _], rhs: ImmSpan[T, _], msg: String = "") raises:
    """Asserts that two `ImmSpan` values are equal."""
    if lhs != rhs:
        if msg.byte_length() > 0:
            raise Error(t"AssertionError: {lhs} != {rhs} ({msg})")
        raise Error(t"AssertionError: {lhs} != {rhs}")


def assert_not_equal[
    T: Equatable & Writable, //
](lhs: T, rhs: T, msg: String = "") raises:
    """Asserts that `lhs != rhs`."""
    if lhs == rhs:
        if msg.byte_length() > 0:
            raise Error(t"AssertionError: {lhs} == {rhs} ({msg})")
        raise Error(t"AssertionError: {lhs} == {rhs}")


struct AssertRaises:
    """Context manager asserting that its body raises any error."""

    def __init__(out self):
        pass

    def __enter__(self):
        pass

    def __exit__(self) raises:
        raise Error("AssertionError: expected block to raise an error")

    @inline(.always)
    def __exit__[CaughtError: AnyType](self, error: CaughtError) -> Bool:
        return True


struct AssertRaisesWithMessage:
    """Context manager asserting that its body raises an error containing a substring.
    """

    var _contains: String

    def __init__(out self, contains: String):
        self._contains = contains

    def __enter__(self):
        pass

    def __exit__(self) raises:
        raise Error(
            t"AssertionError: expected error containing '{self._contains}',"
            t" but block did not raise"
        )

    def __exit__[CaughtError: AnyType](self, error: CaughtError) -> Bool:
        comptime assert conforms_to(
            CaughtError, Writable
        ), "assert_raises(contains=...) requires a Writable error type"
        return self._contains in String(error)


def assert_raises() -> AssertRaises:
    """Returns a context manager that succeeds if the `with` block raises."""
    return AssertRaises()


def assert_raises(*, contains: String) -> AssertRaisesWithMessage:
    """Returns a context manager matching raised error messages containing `contains`.
    """
    return AssertRaisesWithMessage(contains)


def parse_filter_arg() -> String:
    """Parses optional `--filter <substr>` or `--filter=<substr>` from CLI argv.
    """
    var args = argv()
    var n = len(args)
    var i = 1
    while i < n:
        var a = String(args[i])
        if a == "--filter" and i + 1 < n:
            return String(args[i + 1])
        if a.startswith("--filter="):
            return String(a[byte=9:])
        i += 1
    return String()


struct TestRunner:
    """Zero-reflection explicit unit test runner with runtime `--filter` support.
    """

    var suite_name: String
    var filter: String
    var total_run: Int
    var total_passed: Int
    var total_failed: Int
    var total_skipped: Int

    def __init__(out self, suite_name: String, filter: String = ""):
        self.suite_name = suite_name
        self.filter = filter
        self.total_run = 0
        self.total_passed = 0
        self.total_failed = 0
        self.total_skipped = 0

    def run(mut self, name: String, test_fn: def() thin raises -> None):
        """Runs `test_fn` unless filtered out by `self.filter`."""
        if self.filter.byte_length() > 0:
            if self.filter not in name and self.filter not in self.suite_name:
                self.total_skipped += 1
                return
        self.total_run += 1
        try:
            test_fn()
            self.total_passed += 1
        except e:
            self.total_failed += 1
            print(
                "FAIL ",
                self.suite_name,
                "::",
                name,
                ": ",
                e,
                sep="",
                file=stderr,
            )

    def finish(self) raises:
        """Prints suite summary and raises if any executed test failed."""
        if self.filter.byte_length() > 0 and self.total_run == 0:
            return
        print(
            "Running ",
            self.total_run,
            " tests for ",
            self.suite_name,
            sep="",
        )
        print(
            "Summary [",
            self.suite_name,
            "] ",
            self.total_run,
            " tests run: ",
            self.total_passed,
            " passed, ",
            self.total_failed,
            " failed, ",
            self.total_skipped,
            " skipped",
            sep="",
        )
        if self.total_failed > 0:
            raise Error(
                t"suite {self.suite_name} failed"
                t" ({self.total_failed}/{self.total_run})"
            )
