#!/usr/bin/env python3
"""Full-corpus conformance & error-clustering runner for `bin/mo-check-v4`.

Runs all 6 corpora using `MO_V4_MODULAR_DIR` and `MO_V4_DEPS_DIR` (falling back
to `/home/antigravity/deps/modular` and `/home/antigravity/deps`):
  - stdlib   (293 files): -I $MOD/Mojo/stdlib
  - max      (146 files): -I $MOD/max/mojo -I $MOD/Mojo/stdlib
  - kernels  (611 files): -I $MOD/max/kernels/src -I $MOD/max/kernels/src/graph_compiler
                          -I $MOD/max/mojo -I $MOD/Mojo/stdlib
  - mostra   ( 23 files): -I $DEPS/mostra
  - motoml   ( 25 files): -I $DEPS/motoml
  - mnist    ( 10 files): -I $DEPS/mnist_mojo

Per-corpus wall time, exact child peak RSS (`os.wait4` ru_maxrss), error/warning
totals, error-code breakdown, and top error-message clusters are reported.
Pass `--strict-zero` to exit 1 if any checked corpus has > 0 errors (or crashes).
"""

from __future__ import annotations

import argparse
import collections
import dataclasses
import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import time
from typing import Any


DEFAULT_MODULAR_DIR = "/home/antigravity/deps/modular"
DEFAULT_DEPS_DIR = "/home/antigravity/deps"
REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
DEFAULT_BIN = REPO_ROOT / "bin" / "mo-check-v4"


@dataclasses.dataclass(frozen=True)
class CorpusSpec:
    name: str
    target: pathlib.Path
    include_roots: tuple[pathlib.Path, ...]
    expected_files: int
    is_sibling: bool = False


def build_corpus_specs(mod_dir: pathlib.Path, deps_dir: pathlib.Path) -> list[CorpusSpec]:
    return [
        CorpusSpec(
            name="stdlib",
            target=mod_dir / "Mojo" / "stdlib" / "std",
            include_roots=(mod_dir / "Mojo" / "stdlib",),
            expected_files=293,
        ),
        CorpusSpec(
            name="max",
            target=mod_dir / "max" / "mojo" / "max",
            include_roots=(
                mod_dir / "max" / "mojo",
                mod_dir / "Mojo" / "stdlib",
            ),
            expected_files=146,
        ),
        CorpusSpec(
            name="kernels",
            target=mod_dir / "max" / "kernels" / "src",
            include_roots=(
                mod_dir / "max" / "kernels" / "src",
                mod_dir / "max" / "kernels" / "src" / "graph_compiler",
                mod_dir / "max" / "mojo",
                mod_dir / "Mojo" / "stdlib",
            ),
            expected_files=611,
        ),
        CorpusSpec(
            name="mostra",
            target=deps_dir / "mostra" / "src",
            include_roots=(deps_dir / "mostra",),
            expected_files=23,
            is_sibling=True,
        ),
        CorpusSpec(
            name="motoml",
            target=deps_dir / "motoml" / "src",
            include_roots=(deps_dir / "motoml",),
            expected_files=25,
            is_sibling=True,
        ),
        CorpusSpec(
            name="mnist",
            target=deps_dir / "mnist_mojo" / "src",
            include_roots=(deps_dir / "mnist_mojo",),
            expected_files=10,
            is_sibling=True,
        ),
    ]


_QUOTED_RE = re.compile(r"'[^']*'")
_INT_RE = re.compile(r"\b\d+\b")
_WS_RE = re.compile(r"\s+")


def normalize_message(msg: str) -> str:
    """Collapse quoted names and numbers so structurally identical errors cluster."""
    s = _QUOTED_RE.sub("'<X>'", msg)
    s = _INT_RE.sub("<N>", s)
    s = _WS_RE.sub(" ", s).strip()
    return s


def count_mojo_files(target: pathlib.Path) -> int:
    if target.is_file():
        return 1
    if not target.is_dir():
        return 0
    return sum(1 for _ in target.rglob("*.mojo"))


def run_with_wait4(
    cmd: list[str],
    cwd: pathlib.Path,
    timeout_s: float | None,
) -> tuple[int, str, str, float, float]:
    """Run subprocess, capturing stdout/stderr, wall ms, and exact child peak RSS MiB."""
    with (
        tempfile.TemporaryFile(mode="w+b") as out_f,
        tempfile.TemporaryFile(mode="w+b") as err_f,
    ):
        t0 = time.perf_counter_ns()
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            stdout=out_f,
            stderr=err_f,
        )
        timed_out = False
        ru_maxrss_kb = 0
        returncode = -1
        deadline = None if timeout_s is None else (time.monotonic() + timeout_s)
        try:
            while True:
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        timed_out = True
                        proc.kill()
                        _, status, rusage = os.wait4(proc.pid, 0)
                        ru_maxrss_kb = rusage.ru_maxrss
                        returncode = os.waitstatus_to_exitcode(status)
                        break
                    pid, status, rusage = os.wait4(proc.pid, os.WNOHANG)
                    if pid != 0:
                        ru_maxrss_kb = rusage.ru_maxrss
                        returncode = os.waitstatus_to_exitcode(status)
                        break
                    time.sleep(min(0.05, remaining))
                else:
                    _, status, rusage = os.wait4(proc.pid, 0)
                    ru_maxrss_kb = rusage.ru_maxrss
                    returncode = os.waitstatus_to_exitcode(status)
                    break
        finally:
            # Ensure subprocess.Popen does not leak or leave proc un-reaped.
            proc.returncode = returncode
            t1 = time.perf_counter_ns()

        out_f.seek(0)
        err_f.seek(0)
        stdout = out_f.read().decode("utf-8", errors="replace")
        stderr = err_f.read().decode("utf-8", errors="replace")
        if timed_out:
            stderr = f"{stderr}\n[test_kernels_corpus] timed out after {timeout_s}s".strip()
        wall_ms = (t1 - t0) / 1_000_000.0
        # Linux ru_maxrss is in KiB; macOS is bytes.
        peak_rss_mib = (
            ru_maxrss_kb / (1024.0 * 1024.0)
            if sys.platform == "darwin"
            else ru_maxrss_kb / 1024.0
        )
        return returncode, stdout, stderr, wall_ms, peak_rss_mib


def analyze_corpus(
    bin_path: pathlib.Path,
    spec: CorpusSpec,
    mod_dir: pathlib.Path,
    top_n: int,
    jobs: int | None,
    with_sibling_deps: bool,
    extra_includes: list[str],
    extra_args: list[str],
    timeout_s: float | None,
    raw_top_n: int,
) -> dict[str, Any]:
    file_count = count_mojo_files(spec.target)
    if not spec.target.exists():
        return {
            "name": spec.name,
            "target": str(spec.target),
            "include_roots": [str(p) for p in spec.include_roots],
            "files": 0,
            "expected_files": spec.expected_files,
            "exit_code": 2,
            "crashed": True,
            "parse_error": f"target does not exist: {spec.target}",
            "errors": 0,
            "warnings": 0,
            "wall_ms": 0.0,
            "peak_rss_mib": 0.0,
            "code_counts": [],
            "message_clusters": [],
            "raw_clusters": [],
            "top_files": [],
        }

    includes = [str(p) for p in spec.include_roots]
    if with_sibling_deps and spec.is_sibling:
        for extra in (
            spec.target,
            mod_dir / "max" / "mojo",
            mod_dir / "max" / "kernels" / "src",
            mod_dir / "max" / "kernels" / "src" / "graph_compiler",
            mod_dir / "Mojo" / "stdlib",
        ):
            s = str(extra)
            if s not in includes:
                includes.append(s)
    for inc in extra_includes:
        if inc not in includes:
            includes.append(inc)

    cmd = [str(bin_path), "--output-format", "json"]
    if jobs is not None:
        cmd.extend(["-j", str(jobs)])
    for inc in includes:
        cmd.extend(["-I", inc])
    cmd.extend(extra_args)
    cmd.append(str(spec.target))

    rc, stdout, stderr, wall_ms, peak_rss_mib = run_with_wait4(cmd, REPO_ROOT, timeout_s)

    parse_error = ""
    crashed = rc not in (0, 1)
    summary_errors = 0
    summary_warnings = 0
    code_counter: collections.Counter[str] = collections.Counter()
    msg_cluster_counter: collections.Counter[tuple[str, str]] = collections.Counter()
    msg_cluster_example: dict[tuple[str, str], str] = {}
    msg_cluster_loc: dict[tuple[str, str], str] = {}
    raw_msg_counter: collections.Counter[tuple[str, str]] = collections.Counter()
    file_counter: collections.Counter[str] = collections.Counter()
    attr_counter: collections.Counter[str] = collections.Counter()

    try:
        payload = json.loads(stdout)
    except json.JSONDecodeError as exc:
        parse_error = f"invalid JSON stdout ({exc}); stderr={stderr[:400]!r}"
        crashed = True
        payload = None

    if isinstance(payload, dict):
        summary = payload.get("summary", {})
        if isinstance(summary, dict):
            summary_errors = int(summary.get("errors", 0))
            summary_warnings = int(summary.get("warnings", 0))
        diags = payload.get("diagnostics", [])
        if isinstance(diags, list):
            for d in diags:
                if not isinstance(d, dict):
                    continue
                if d.get("severity") != "error":
                    continue
                code = str(d.get("code", "UNKNOWN"))
                msg = str(d.get("message", ""))
                span = d.get("span") or {}
                fpath = str(span.get("file", ""))
                line = span.get("line", 0)
                col = span.get("col", 0)
                loc = f"{fpath}:{line}:{col}" if fpath else ""
                key = (code, normalize_message(msg))
                code_counter[code] += 1
                msg_cluster_counter[key] += 1
                if key not in msg_cluster_example:
                    msg_cluster_example[key] = msg
                    msg_cluster_loc[key] = loc
                raw_msg_counter[(code, msg)] += 1
                if fpath:
                    file_counter[fpath] += 1
                if code == "E_NO_ATTRIBUTE":
                    quoted = _QUOTED_RE.findall(msg)
                    if len(quoted) >= 2:
                        attr_counter[f"{quoted[0]}.{quoted[1].strip(chr(39))}"] += 1
                    else:
                        attr_counter[msg] += 1

    message_clusters = [
        {
            "count": count,
            "code": code,
            "pattern": pattern,
            "example": msg_cluster_example[(code, pattern)],
            "example_loc": msg_cluster_loc[(code, pattern)],
        }
        for (code, pattern), count in msg_cluster_counter.most_common(top_n)
    ]
    raw_clusters = [
        {"count": count, "code": code, "message": msg}
        for (code, msg), count in raw_msg_counter.most_common(raw_top_n)
    ]
    return {
        "name": spec.name,
        "target": str(spec.target),
        "include_roots": includes,
        "files": file_count,
        "expected_files": spec.expected_files,
        "exit_code": rc,
        "crashed": crashed,
        "parse_error": parse_error,
        "stderr": stderr[:1000] if stderr else "",
        "errors": summary_errors,
        "warnings": summary_warnings,
        "wall_ms": round(wall_ms, 2),
        "peak_rss_mib": round(peak_rss_mib, 2),
        "code_counts": code_counter.most_common(),
        "message_clusters": message_clusters,
        "raw_clusters": raw_clusters,
        "top_no_attr": attr_counter.most_common(raw_top_n),
        "top_files": file_counter.most_common(10),
    }


def print_report(results: list[dict[str, Any]], top_n: int, mod_dir: pathlib.Path) -> None:
    header = (
        f"{'Corpus':<10} {'Files':>6} {'Errors':>7} {'Warns':>6} "
        f"{'Wall(ms)':>10} {'Wall(s)':>8} {'RSS(MiB)':>9} {'Exit':>5}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        file_str = str(r["files"])
        if r["files"] != r["expected_files"]:
            file_str = f"{r['files']}!"
        exit_str = "CRASH" if r["crashed"] else str(r["exit_code"])
        print(
            f"{r['name']:<10} {file_str:>6} {r['errors']:>7} {r['warnings']:>6} "
            f"{r['wall_ms']:>10.1f} {r['wall_ms'] / 1000.0:>8.2f} "
            f"{r['peak_rss_mib']:>9.2f} {exit_str:>5}"
        )

    for r in results:
        if r["parse_error"]:
            print(f"\n[{r['name']}] ERROR: {r['parse_error']}")
            continue
        if r["errors"] == 0 and r["warnings"] == 0:
            continue
        print(
            f"\n=== {r['name']} ({r['files']} files, {r['errors']} errors, "
            f"{r['warnings']} warnings, {r['wall_ms'] / 1000.0:.2f}s, "
            f"{r['peak_rss_mib']:.2f} MiB RSS) ==="
        )
        codes_str = ", ".join(f"{c}={n}" for c, n in r["code_counts"])
        print(f"Codes: {codes_str}")
        print(f"Top {top_n} error clusters:")
        for idx, cl in enumerate(r["message_clusters"], start=1):
            loc = cl["example_loc"]
            if loc.startswith(str(mod_dir) + "/"):
                loc = loc[len(str(mod_dir)) + 1 :]
            print(
                f"  {idx:>2}. {cl['count']:>5}  [{cl['code']}] {cl['pattern']}"
                f"  (e.g. {cl['example']!r} @ {loc})"
            )
        if r["top_no_attr"]:
            print("Top E_NO_ATTRIBUTE pairs:")
            for item, count in r["top_no_attr"][:15]:
                print(f"  {count:>5}  {item}")
        if r["raw_clusters"]:
            print("Top raw messages:")
            for rc_item in r["raw_clusters"][:10]:
                print(f"  {rc_item['count']:>5}  [{rc_item['code']}] {rc_item['message']}")
        if r["top_files"]:
            print("Top failing files:")
            for fpath, count in r["top_files"][:10]:
                rel = fpath
                if rel.startswith(str(mod_dir) + "/"):
                    rel = rel[len(str(mod_dir)) + 1 :]
                print(f"  {count:>5}  {rel}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run mo-check-v4 across all 6 Mojo corpora")
    parser.add_argument("--bin", type=pathlib.Path, default=DEFAULT_BIN, help="Path to mo-check-v4")
    parser.add_argument(
        "--corpora",
        type=str,
        default="",
        help="Comma-separated subset of corpora (stdlib,max,kernels,mostra,motoml,mnist)",
    )
    parser.add_argument("--top", type=int, default=15, help="Top error clusters per corpus")
    parser.add_argument("--raw-top", type=int, default=15, help="Top raw messages / attrs per corpus")
    parser.add_argument("-j", "--jobs", type=int, default=None, help="Pass -j N to mo-check-v4")
    parser.add_argument(
        "--with-sibling-deps",
        action="store_true",
        help="Also pass target/src + modular stdlib/max/kernels -I roots for sibling corpora",
    )
    parser.add_argument(
        "-I",
        "--extra-include",
        action="append",
        default=[],
        help="Additional -I root passed to every corpus (repeatable)",
    )
    parser.add_argument(
        "--extra-arg",
        action="append",
        default=[],
        help="Additional raw CLI flag passed to mo-check-v4 (repeatable)",
    )
    parser.add_argument("--timeout", type=float, default=300.0, help="Per-corpus timeout in seconds")
    parser.add_argument("--json-out", type=pathlib.Path, default=None, help="Write JSON report here")
    parser.add_argument(
        "--strict-zero",
        action="store_true",
        help="Exit 1 if any checked corpus has > 0 errors or crashes",
    )
    args = parser.parse_args()

    if not args.bin.is_file():
        print(f"error: binary not found: {args.bin}", file=sys.stderr)
        return 2

    mod_dir = pathlib.Path(os.environ.get("MO_V4_MODULAR_DIR", DEFAULT_MODULAR_DIR))
    deps_dir = pathlib.Path(os.environ.get("MO_V4_DEPS_DIR", DEFAULT_DEPS_DIR))
    all_specs = build_corpus_specs(mod_dir, deps_dir)

    if args.corpora.strip():
        wanted = {s.strip() for s in args.corpora.split(",") if s.strip()}
        known = {s.name for s in all_specs}
        unknown = sorted(wanted - known)
        if unknown:
            print(f"error: unknown corpus name(s): {', '.join(unknown)}", file=sys.stderr)
            return 2
        specs = [s for s in all_specs if s.name in wanted]
    else:
        specs = all_specs

    results: list[dict[str, Any]] = []
    for spec in specs:
        results.append(
            analyze_corpus(
                bin_path=args.bin,
                spec=spec,
                mod_dir=mod_dir,
                top_n=args.top,
                jobs=args.jobs,
                with_sibling_deps=args.with_sibling_deps,
                extra_includes=args.extra_include,
                extra_args=args.extra_arg,
                timeout_s=args.timeout if args.timeout > 0 else None,
                raw_top_n=args.raw_top,
            )
        )

    print_report(results, args.top, mod_dir)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(
                {
                    "bin": str(args.bin),
                    "modular_dir": str(mod_dir),
                    "deps_dir": str(deps_dir),
                    "results": results,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    any_crash = any(r["crashed"] for r in results)
    any_errors = any(r["errors"] > 0 for r in results)
    if any_crash:
        return 1
    if args.strict_zero and any_errors:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
