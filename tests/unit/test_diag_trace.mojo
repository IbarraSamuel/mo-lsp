"""Unit tests for zero-cost compile-time debug tracing (`mo_check.diag.trace`)."""

from _harness import (
    TestRunner,
    assert_equal,
    assert_false,
    assert_true,
    parse_filter_arg,
)
from mo_check.diag.trace import is_trace_enabled, trace_log
from mo_check.diag.trace import (
    is_trace_enabled as trace_mod_is_enabled,
    trace_log as trace_mod_log,
)


def test_trace_disabled_by_default() raises:
    assert_false(is_trace_enabled())
    assert_false(trace_mod_is_enabled())

    var comptime_branch_taken = False
    comptime if is_trace_enabled():
        comptime_branch_taken = True
    assert_false(comptime_branch_taken)


def test_trace_log_silent_noop_all_string_forms() raises:
    var owned_tag = String("sema")
    var owned_msg = String("owned string payload")
    var static_tag: StaticString = "eval"
    var span_msg = StringSpan(owned_msg)

    # All string forms compile cleanly and execute as silent zero-cost no-ops.
    trace_log("diag", "literal payload")
    trace_log(owned_tag, owned_msg)
    trace_log(String("loader"), String("temporary owned strings"))
    trace_log(static_tag, span_msg)
    trace_log(tag="driver", msg="keyword args")
    trace_mod_log("trace_mod", "direct module re-export")

    assert_equal(owned_tag, "sema")
    assert_true(owned_msg.byte_length() > 0)


def run_suite(filter: String = "") raises:
    var runner = TestRunner("test_diag_trace", filter)
    runner.run("test_trace_disabled_by_default", test_trace_disabled_by_default)
    runner.run(
        "test_trace_log_silent_noop_all_string_forms",
        test_trace_log_silent_noop_all_string_forms,
    )
    runner.finish()


def main() raises:
    run_suite(parse_filter_arg())
