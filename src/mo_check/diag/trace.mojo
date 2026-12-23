"""Zero-cost compile-time debug tracing guarded by `-D MO_CHECK_TRACE`."""

from std.sys import stderr
from std.sys.defines import is_defined


@inline(.always)
def is_trace_enabled() -> Bool:
    """Returns True iff compiled with `-D MO_CHECK_TRACE` or `-D MO_CHECK_TRACE=1`.

    Evaluates strictly at compile time so branches guarded by
    `comptime if is_trace_enabled():` are completely eliminated in default builds.
    """
    comptime if is_defined["MO_CHECK_TRACE"]():
        return True
    else:
        return False


@inline(.always)
def trace_log(tag: StringSpan[_], msg: StringSpan[_]):
    """Emits a debug trace line to stderr when compiled with `-D MO_CHECK_TRACE`.

    In default builds (`MO_CHECK_TRACE` undefined), compiles to a complete
    zero-cost no-op with zero I/O and zero output.
    """
    comptime if is_defined["MO_CHECK_TRACE"]():
        print(
            "[mo-check:trace][",
            tag,
            "] ",
            msg,
            sep="",
            file=stderr,
            flush=True,
        )
