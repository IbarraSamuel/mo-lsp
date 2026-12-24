"""Zero-dependency lightweight unit test harness for mo_v4."""

from std.sys import argv, stderr


def assert_true[
    T: Boolable, //
](val: T, msg: String = "condition was unexpectedly False") raises:
    if not val:
        raise Error(t"AssertionError: {msg}")


def assert_false[
    T: Boolable, //
](val: T, msg: String = "condition was unexpectedly True") raises:
    if val:
        raise Error(t"AssertionError: {msg}")


def assert_equal[
    T: Equatable & Writable, //
](lhs: T, rhs: T, msg: String = "") raises:
    if lhs != rhs:
        if msg.byte_length() > 0:
            raise Error(t"AssertionError: {lhs} != {rhs} ({msg})")
        raise Error(t"AssertionError: {lhs} != {rhs}")


def assert_not_equal[
    T: Equatable & Writable, //
](lhs: T, rhs: T, msg: String = "") raises:
    if lhs == rhs:
        if msg.byte_length() > 0:
            raise Error(t"AssertionError: {lhs} == {rhs} ({msg})")
        raise Error(t"AssertionError: {lhs} == {rhs}")


struct AssertRaises:
    def __init__(out self):
        pass

    def __enter__(self):
        pass

    def __exit__(self) raises:
        raise Error("AssertionError: expected block to raise an error")

    @inline(.always)
    def __exit__[CaughtError: AnyType](self, error: CaughtError) -> Bool:
        return True


def assert_raises() -> AssertRaises:
    return AssertRaises()


struct TestRunner:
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
        print(
            "Summary [",
            self.suite_name,
            "] ",
            self.total_run,
            " run, ",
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
