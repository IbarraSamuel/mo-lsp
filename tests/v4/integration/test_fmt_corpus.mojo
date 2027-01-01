"""Integration corpus, comment-preservation, idempotency, and benchmark test for `mo_v4.fmt`.

Validates across `src/mo_v4`, `cmd`, `tests/v4/unit`, and (when present)
`third_party/perno`:
1. Zero crashes and zero safety-verifier failures (`res.ok == True`).
2. Independent `TOK_COMMENT` count and trimmed-payload equality using `PARSE_FULL`.
3. Strict 3-pass idempotency:
   - `res1.changed == (res1.text != src)`
   - `res2 = format_source(res1.text, opts)` has `ok`, `not changed`, `text == res1.text`
   - `res3 = format_source(res2.text, opts)` has `ok`, `not changed`, `text == res1.text`
4. Cold and warm timing breakdown for `src/mo_v4/sema_expr/check_body.mojo`.
"""

from std.collections import List
from std.os import listdir
from std.os.path import isdir
from std.sys import argv
from std.time import perf_counter_ns

from mo_v4.fmt import FormatOptions, format_source, format_tree
from mo_v4.syntax import (
    GreenHandle,
    PARSE_FULL,
    PARSE_STRUCTURED,
    SyntaxKind,
    parse_source,
)


def _read_file_text(path: String) raises -> String:
    with open(path, "r") as fh:
        var raw = fh.read_bytes()
        return String(from_utf8=raw)


def _collect_mojo_files(dir_path: String, mut out: List[String]) raises:
    var entries = listdir(dir_path)
    for i in range(len(entries)):
        var name = entries[i]
        var full = dir_path + "/" + name
        if name.endswith(".mojo"):
            out.append(full)
        elif isdir(full):
            _collect_mojo_files(full, out)


def _dir_exists(dir_path: String) -> Bool:
    return isdir(dir_path)


def _sort_strings(mut xs: List[String]):
    var n = len(xs)
    for i in range(1, n):
        var key = xs[i]
        var j = i - 1
        while j >= 0 and xs[j] > key:
            xs[j + 1] = xs[j]
            j -= 1
        xs[j + 1] = key


def _count_lines(s: String) -> Int:
    var bs = s.as_bytes()
    var count = 0
    for i in range(len(bs)):
        if bs[i] == UInt8(ord("\n")):
            count += 1
    if len(bs) > 0 and bs[len(bs) - 1] != UInt8(ord("\n")):
        count += 1
    return count


def _fmt_ms(ns: UInt64) -> String:
    var w = ns // 1_000_000
    var f = (ns % 1_000_000) // 10_000
    var pad = String("0") if f < 10 else String("")
    return String(w) + "." + pad + String(f) + " ms"


def _trim_comment_span(bs: Span[UInt8, _]) -> String:
    var end = len(bs)
    while end > 0:
        var b = bs[end - 1]
        if (
            b == UInt8(ord(" "))
            or b == UInt8(ord("\t"))
            or b == UInt8(ord("\r"))
            or b == UInt8(ord("\n"))
        ):
            end -= 1
        else:
            break
    return String(StringSpan(unsafe_from_utf8=bs[0:end]))


def _extract_comments_full(src: String) -> List[String]:
    var tree = parse_source(src, PARSE_FULL)
    ref arena = tree.arena[]
    var out = List[String]()
    var stack = List[GreenHandle](capacity=64)
    stack.append(tree.root)
    while len(stack) > 0:
        var h = stack.pop()
        if h.is_token():
            if arena.child_kind(h) == SyntaxKind.TOK_COMMENT:
                out.append(_trim_comment_span(arena.token_bytes_span(h)))
        else:
            var n = arena.node_child_count(h)
            for i in range(n - 1, -1, -1):
                stack.append(arena.node_child_at(h, i))
    return out^


def _comments_match(
    src: String, formatted: String
) -> Tuple[Bool, String]:
    var c0 = _extract_comments_full(src)
    var c1 = _extract_comments_full(formatted)
    if len(c0) != len(c1):
        return (
            False,
            String(
                t"comment count mismatch: orig={len(c0)} formatted={len(c1)}"
            ),
        )
    for i in range(len(c0)):
        if c0[i] != c1[i]:
            return (
                False,
                String(
                    t"comment mismatch at #{i}: orig='{c0[i]}' formatted='{c1[i]}'"
                ),
            )
    return (True, "")


def _sort_u64(mut xs: List[UInt64]):
    for i in range(1, len(xs)):
        var key = xs[i]
        var j = i - 1
        while j >= 0 and xs[j] > key:
            xs[j + 1] = xs[j]
            j -= 1
        xs[j + 1] = key


def _bench_check_body(path: String, opts: FormatOptions) raises:
    var src = _read_file_text(path)
    var lines = _count_lines(src)
    var bytes = src.byte_length()

    var t_cold0 = perf_counter_ns()
    var r_cold = format_source(src, opts)
    var dt_cold = UInt64(perf_counter_ns() - t_cold0)
    if not r_cold.ok:
        raise Error("check_body cold format failed: " + r_cold.error)

    var runs = 7
    var total_times = List[UInt64](capacity=runs)
    var parse_times = List[UInt64](capacity=runs)
    var fmt_times = List[UInt64](capacity=runs)
    var fmt_noverify_times = List[UInt64](capacity=runs)
    var opts_noverify = opts.copy()
    opts_noverify.safe_verify = False

    for _ in range(runs):
        var t0 = perf_counter_ns()
        var tree = parse_source(src, PARSE_STRUCTURED)
        var t1 = perf_counter_ns()
        var rf = format_tree(src, tree, opts)
        var t2 = perf_counter_ns()
        if not rf.ok:
            raise Error("check_body warm format failed: " + rf.error)
        var t3 = perf_counter_ns()
        var rn = format_tree(src, tree, opts_noverify)
        var t4 = perf_counter_ns()
        if not rn.ok:
            raise Error("check_body noverify format failed: " + rn.error)
        parse_times.append(UInt64(t1 - t0))
        fmt_times.append(UInt64(t2 - t1))
        total_times.append(UInt64(t2 - t0))
        fmt_noverify_times.append(UInt64(t4 - t3))

    _sort_u64(total_times)
    _sort_u64(parse_times)
    _sort_u64(fmt_times)
    _sort_u64(fmt_noverify_times)
    var mid = runs // 2
    print(
        "[bench] "
        + path
        + " lines="
        + String(lines)
        + " bytes="
        + String(bytes)
        + " cold="
        + _fmt_ms(dt_cold)
        + " warm_total(med="
        + _fmt_ms(total_times[mid])
        + ", min="
        + _fmt_ms(total_times[0])
        + ", max="
        + _fmt_ms(total_times[runs - 1])
        + ") parse_med="
        + _fmt_ms(parse_times[mid])
        + " fmt_verify_med="
        + _fmt_ms(fmt_times[mid])
        + " fmt_noverify_med="
        + _fmt_ms(fmt_noverify_times[mid])
        + " changed="
        + String(r_cold.changed)
    )


def main() raises:
    var args = argv()
    var include_perno = True
    var bench_only = False
    for i in range(1, len(args)):
        var a = String(args[i])
        if a == "--no-perno":
            include_perno = False
        elif a == "--bench-only":
            bench_only = True
        else:
            raise Error("unknown argument: " + a)

    var opts = FormatOptions()
    var check_body_path = String("src/mo_v4/sema_expr/check_body.mojo")
    if bench_only:
        print("=== mo_v4.fmt check_body.mojo Benchmark ===")
        _bench_check_body(check_body_path, opts)
        print("PASS test_fmt_corpus (bench-only)")
        return

    print("=== mo_v4.fmt Corpus, Comment & Idempotency Suite ===")
    var roots = List[String]()
    roots.append("src/mo_v4")
    roots.append("cmd")
    roots.append("tests/v4/unit")
    if include_perno and _dir_exists("third_party/perno"):
        roots.append("third_party/perno")

    _bench_check_body(check_body_path, opts)

    var total_files = 0
    var total_lines = 0
    var total_bytes = 0
    var total_changed = 0
    var total_failures = 0
    var failure_msgs = List[String]()

    var t_all0 = perf_counter_ns()
    for ri in range(len(roots)):
        var root = roots[ri]
        var r_paths = List[String]()
        _collect_mojo_files(root, r_paths)
        if len(r_paths) == 0:
            if root == "third_party/perno":
                print("[fmt-corpus] " + root + " skipped (empty directory)")
                continue
            raise Error("required corpus root contains no .mojo files: " + root)
        _sort_strings(r_paths)

        var r_lines = 0
        var r_bytes = 0
        var r_changed = 0
        var r_fails = 0
        var r_comments_checked = 0
        var t0 = perf_counter_ns()

        for i in range(len(r_paths)):
            var p = r_paths[i]
            var src = _read_file_text(p)
            r_bytes += src.byte_length()
            r_lines += _count_lines(src)

            var r1 = format_source(src, opts)
            if not r1.ok:
                r_fails += 1
                failure_msgs.append(
                    "FAIL r1 " + p + " kind=" + String(r1.error_kind) + ": " + r1.error
                )
                continue

            var exp_changed = r1.text != src
            if r1.changed != exp_changed:
                r_fails += 1
                failure_msgs.append(
                    "FAIL changed_flag "
                    + p
                    + " got="
                    + String(r1.changed)
                    + " exp="
                    + String(exp_changed)
                )
                continue
            if r1.changed:
                r_changed += 1

            var cm = _comments_match(src, r1.text)
            r_comments_checked += 1
            if not cm[0]:
                r_fails += 1
                failure_msgs.append("FAIL comments " + p + ": " + cm[1])
                continue

            var r2 = format_source(r1.text, opts)
            if not r2.ok or r2.changed or r2.text != r1.text:
                r_fails += 1
                failure_msgs.append(
                    "FAIL idemp2 "
                    + p
                    + " ok="
                    + String(r2.ok)
                    + " changed="
                    + String(r2.changed)
                    + " err="
                    + r2.error
                )
                continue

            var r3 = format_source(r2.text, opts)
            if not r3.ok or r3.changed or r3.text != r1.text:
                r_fails += 1
                failure_msgs.append(
                    "FAIL idemp3 "
                    + p
                    + " ok="
                    + String(r3.ok)
                    + " changed="
                    + String(r3.changed)
                    + " err="
                    + r3.error
                )
                continue

        var dt = UInt64(perf_counter_ns() - t0)
        total_files += len(r_paths)
        total_lines += r_lines
        total_bytes += r_bytes
        total_changed += r_changed
        total_failures += r_fails
        print(
            "[fmt-corpus] "
            + root
            + " files="
            + String(len(r_paths))
            + " lines="
            + String(r_lines)
            + " bytes="
            + String(r_bytes)
            + " changed="
            + String(r_changed)
            + " comments_checked="
            + String(r_comments_checked)
            + " failures="
            + String(r_fails)
            + " time="
            + _fmt_ms(dt)
        )

    var dt_all = UInt64(perf_counter_ns() - t_all0)
    print(
        "[fmt-corpus-total] files="
        + String(total_files)
        + " lines="
        + String(total_lines)
        + " bytes="
        + String(total_bytes)
        + " changed="
        + String(total_changed)
        + " failures="
        + String(total_failures)
        + " time="
        + _fmt_ms(dt_all)
    )

    if total_failures > 0:
        var limit = len(failure_msgs) if len(failure_msgs) < 50 else 50
        for i in range(limit):
            print(failure_msgs[i])
        if len(failure_msgs) > limit:
            print("... (" + String(len(failure_msgs) - limit) + " more failures)")
        raise Error(
            "test_fmt_corpus failed with " + String(total_failures) + " failures"
        )

    print("PASS test_fmt_corpus")
