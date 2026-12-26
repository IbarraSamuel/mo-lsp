#!/usr/bin/env python3
"""Unified CI entrypoint for `mo-lsp` v4.

Runs:
  1. `tests/v4/invariants/lint_v4.py`
  2. `tools/v4_build.py --all` (or `--release`; skipped with `--skip-build`)
  3. `tools/v4_test.py` (sets `MO_V4_DUMP_GOLDEN_OUT` for step 4)
  4. `tools/v4_oracles/mojodoc_golden.py compare` against `.cache/std_golden.json`
  5. `tests/v4/conformance/test_kernels_corpus.py --with-sibling-deps`
     (asserts 0 crashes on all checked corpora and 0 errors on
      `stdlib`, `max`, `kernels`, `motoml`, `mnist`; reports `mostra` info)
  6. Self-host `bin/mo-check-v4 -I src -I third_party/perno src/mo_v4` (0 errors)
  7. Self-host `bin/mo-check-v4 -I src src/mo_check` (0 errors)
  8. `tests/v4/conformance/test_lifetimes_suite.py` (0 positive FPs, 0 crashes)
  9. `tools/v4_oracles/run_lit.py -j 4` (report exact pass rate, 0 crashes)
 10. `tools/v4_oracles/lsp_replayer.py` (assert 12/12 PASS, 0 failures)
 11. `tests/v4/fuzz/run_inc_batch_fuzz.py --smoke` (when present)
 12. `tests/v4/fuzz/run_grammar_fuzz.py --smoke` (when present)
"""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import json
import os
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
ZERO_ERROR_CORPORA = ("stdlib", "max", "kernels", "motoml", "mnist")


@dataclass
class StepResult:
    name: str
    status: str  # PASS | FAIL | SKIP
    exit_code: int
    wall_s: float
    summary: str
    command: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "status": self.status,
            "exit_code": self.exit_code,
            "wall_s": round(self.wall_s, 3),
            "summary": self.summary,
            "command": self.command,
            "metrics": self.metrics,
        }


def _run_cmd(
    cmd: list[str],
    *,
    env: dict[str, str] | None = None,
    timeout: float | None = 600.0,
) -> tuple[int, str, str, float]:
    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            cmd,
            cwd=REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout,
        )
        return proc.returncode, proc.stdout, proc.stderr, time.monotonic() - t0
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        err = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        return -9, out, err + f"\n[v4_ci] timeout after {timeout}s", time.monotonic() - t0


def _print_step(res: StepResult) -> None:
    print(f"[{res.status:4s}] {res.name:<22} ({res.wall_s:6.2f}s)  {res.summary}", flush=True)


def step_lint(tmp_dir: Path, strict_warnings: bool, format_check: bool) -> StepResult:
    jout = tmp_dir / "lint_v4.json"
    cmd = [sys.executable, "tests/v4/invariants/lint_v4.py", "--json-out", str(jout)]
    if strict_warnings:
        cmd.append("--strict-warnings")
    if format_check:
        cmd.append("--format-check")
    rc, out, err, dt = _run_cmd(cmd, timeout=180.0)
    metrics: dict[str, Any] = {}
    if jout.is_file():
        data = json.loads(jout.read_text(encoding="utf-8"))
        metrics = data.get("summary", {})
    summary = (
        f"pass={metrics.get('pass', '?')} warn={metrics.get('warn', '?')} "
        f"hard_fail={metrics.get('hard_fail', '?')}"
        if metrics
        else f"rc={rc}"
    )
    if rc != 0:
        tail = (out + "\n" + err).strip().splitlines()[-12:]
        sys.stderr.write("\n".join(tail) + "\n")
    return StepResult("lint_v4", "PASS" if rc == 0 else "FAIL", rc, dt, summary, cmd, metrics)


def step_build(release: bool, skip_build: bool) -> StepResult:
    if skip_build:
        return StepResult("build", "SKIP", 0, 0.0, "--skip-build specified")
    cmd = [sys.executable, "tools/v4_build.py", "--all"]
    if release:
        cmd.append("--release")
    rc, out, err, dt = _run_cmd(cmd, timeout=600.0)
    if rc != 0:
        sys.stderr.write((out + "\n" + err)[-2000:])
    opt_label = "-O3" if release else "-O2"
    summary = f"mo-check-v4 + mo-lsp-v4 ({opt_label} --Werror)" if rc == 0 else f"build failed (rc={rc})"
    return StepResult("build", "PASS" if rc == 0 else "FAIL", rc, dt, summary, cmd, {"opt": opt_label})


def step_unit_tests(golden_candidate: Path, skip_slow: bool) -> StepResult:
    env = os.environ.copy()
    env["MO_V4_DUMP_GOLDEN_OUT"] = str(golden_candidate)
    cmd = [sys.executable, "tools/v4_test.py"]
    rc, out, err, dt = _run_cmd(cmd, env=env, timeout=900.0 if not skip_slow else 600.0)
    last_line = next(
        (ln.strip() for ln in reversed(out.splitlines()) if ln.startswith("v4 unit tests:")),
        f"rc={rc}",
    )
    if rc != 0:
        sys.stderr.write((out + "\n" + err)[-2000:])
    return StepResult("unit_tests", "PASS" if rc == 0 else "FAIL", rc, dt, last_line, cmd)


def step_mojodoc_golden(
    tmp_dir: Path,
    golden_path: Path,
    candidate_path: Path,
    skip_slow: bool,
) -> StepResult:
    if not golden_path.is_file():
        return StepResult("mojodoc_golden", "SKIP", 0, 0.0, f"golden missing: {golden_path}")

    if not candidate_path.is_file():
        if skip_slow:
            return StepResult(
                "mojodoc_golden",
                "SKIP",
                0,
                0.0,
                "--skip-slow and no candidate JSON produced",
            )
        env = os.environ.copy()
        env["MO_V4_DUMP_GOLDEN_OUT"] = str(candidate_path)
        rc_d, out_d, err_d, dt_d = _run_cmd(
            [sys.executable, "tools/v4_test.py", "--filter", "test_mojoc_lower"],
            env=env,
            timeout=300.0,
        )
        if rc_d != 0 or not candidate_path.is_file():
            sys.stderr.write((out_d + "\n" + err_d)[-1500:])
            return StepResult(
                "mojodoc_golden",
                "FAIL",
                rc_d or 1,
                dt_d,
                "failed to dump std.mojoc candidate JSON via test_mojoc_lower",
            )

    jout = tmp_dir / "mojodoc_cmp.json"
    cmd = [
        sys.executable,
        "tools/v4_oracles/mojodoc_golden.py",
        "compare",
        "--golden",
        str(golden_path),
        "--candidate",
        str(candidate_path),
        "--ignore-meta",
        "--ignore-signature-text",
        "--json-out",
        str(jout),
    ]
    rc, out, err, dt = _run_cmd(cmd, timeout=120.0)
    if not jout.is_file():
        sys.stderr.write((out + "\n" + err)[-1500:])
        return StepResult("mojodoc_golden", "FAIL", rc or 1, dt, f"compare produced no JSON (rc={rc})", cmd)

    report = json.loads(jout.read_text(encoding="utf-8"))
    totals = report.get("totals", {})
    missing = int(totals.get("missing", -1))
    extra = int(totals.get("extra", 0))
    matched = int(totals.get("matched", 0))
    mismatched = int(totals.get("mismatched", 0))
    golden_n = int(totals.get("golden", 0))
    cand_n = int(totals.get("candidate", 0))
    exact_pct = float(report.get("exact_match_pct", 0.0))

    # Gate on valid non-empty comparison with zero missing stdlib entries;
    # sugar/display mismatches remain tracked honestly until S4 printer parity.
    ok = rc in (0, 1) and golden_n > 0 and cand_n > 0 and missing == 0
    summary = (
        f"exact={exact_pct:.2f}% matched={matched}/{golden_n} "
        f"missing={missing} extra={extra} mismatched={mismatched}"
    )
    return StepResult(
        "mojodoc_golden",
        "PASS" if ok else "FAIL",
        rc,
        dt,
        summary,
        cmd,
        {
            "golden": golden_n,
            "candidate": cand_n,
            "matched": matched,
            "missing": missing,
            "extra": extra,
            "mismatched": mismatched,
            "exact_pct": exact_pct,
        },
    )


def step_corpora(
    tmp_dir: Path,
    check_bin: Path,
    skip_slow: bool,
    jobs: int | None,
) -> StepResult:
    jout = tmp_dir / "corpora.json"
    cmd = [
        sys.executable,
        "tests/v4/conformance/test_kernels_corpus.py",
        "--bin",
        str(check_bin),
        "--with-sibling-deps",
        "--json-out",
        str(jout),
    ]
    if skip_slow:
        cmd.extend(["--corpora", "stdlib,max,mostra,motoml,mnist"])
    if jobs is not None and jobs > 0:
        cmd.extend(["-j", str(jobs)])
    rc, out, err, dt = _run_cmd(cmd, timeout=900.0)
    if not jout.is_file():
        sys.stderr.write((out + "\n" + err)[-2000:])
        return StepResult("corpora", "FAIL", rc or 1, dt, f"no JSON report (rc={rc})", cmd)

    payload = json.loads(jout.read_text(encoding="utf-8"))
    results = payload.get("results", [])
    crashed = [r["name"] for r in results if r.get("crashed")]
    bad_zero = [
        f"{r['name']}={r['errors']}"
        for r in results
        if r.get("name") in ZERO_ERROR_CORPORA and int(r.get("errors", 0)) != 0
    ]
    mostra_info = next((r for r in results if r.get("name") == "mostra"), None)
    parts = [
        f"{r['name']}:{r['errors']}e/{r['warnings']}w"
        for r in results
        if r.get("name") != "mostra"
    ]
    if mostra_info is not None:
        parts.append(f"mostra:{mostra_info['errors']}e(info)")
    ok = rc == 0 and not crashed and not bad_zero
    summary = " ".join(parts)
    if crashed:
        summary += f" CRASH={crashed}"
    if bad_zero:
        summary += f" FAIL_NONZERO={bad_zero}"
    return StepResult(
        "corpora",
        "PASS" if ok else "FAIL",
        rc,
        dt,
        summary,
        cmd,
        {
            "crashed": crashed,
            "bad_zero": bad_zero,
            "corpora": {
                r["name"]: {
                    "files": r.get("files"),
                    "errors": r.get("errors"),
                    "warnings": r.get("warnings"),
                    "wall_ms": r.get("wall_ms"),
                    "peak_rss_mib": r.get("peak_rss_mib"),
                    "crashed": r.get("crashed"),
                }
                for r in results
            },
        },
    )


def step_selfhost(name: str, check_bin: Path, include_roots: list[str], target: str) -> StepResult:
    cmd = [str(check_bin)]
    for root in include_roots:
        cmd.extend(["-I", root])
    cmd.extend(["--output-format", "json", target])
    rc, out, err, dt = _run_cmd(cmd, timeout=300.0)
    if rc < 0:
        return StepResult(name, "FAIL", rc, dt, f"crashed with signal {-rc}", cmd)
    try:
        payload = json.loads(out)
    except json.JSONDecodeError as exc:
        return StepResult(name, "FAIL", rc or 1, dt, f"invalid JSON ({exc}): {err[:160]}", cmd)
    st = payload.get("summary", {})
    errors = int(st.get("errors", -1))
    warnings = int(st.get("warnings", 0))
    files = int(st.get("files", st.get("files_checked", 0)))
    ok = rc == 0 and errors == 0
    return StepResult(
        name,
        "PASS" if ok else "FAIL",
        rc,
        dt,
        f"files={files} errors={errors} warnings={warnings}",
        cmd,
        {"files": files, "errors": errors, "warnings": warnings},
    )


def step_lifetimes(tmp_dir: Path, check_bin: Path) -> StepResult:
    jout = tmp_dir / "lifetimes.json"
    cmd = [
        sys.executable,
        "tests/v4/conformance/test_lifetimes_suite.py",
        "--bin",
        str(check_bin),
        "--json-out",
        str(jout),
    ]
    rc, out, err, dt = _run_cmd(cmd, timeout=300.0)
    if not jout.is_file():
        sys.stderr.write((out + "\n" + err)[-1500:])
        return StepResult("lifetimes_suite", "FAIL", rc or 1, dt, f"no JSON report (rc={rc})", cmd)
    report = json.loads(jout.read_text(encoding="utf-8"))
    st = report.get("summary", {})
    pos_fp = int(st.get("positive_false_positives", -1))
    crashes = int(st.get("crashes", -1))
    det = int(st.get("file_level_detected", 0))
    neg = int(st.get("negative_fixtures", 0))
    life_ls = st.get("lifetime_oracle", {}).get("line_sev_recall", 0.0)
    ok = rc == 0 and pos_fp == 0 and crashes == 0
    summary = (
        f"neg_files={det}/{neg} life_line_sev={life_ls:.3f} "
        f"pos_fp={pos_fp} crashes={crashes}"
    )
    return StepResult("lifetimes_suite", "PASS" if ok else "FAIL", rc, dt, summary, cmd, st)


def step_lit(tmp_dir: Path, check_bin: Path, jobs: int) -> StepResult:
    jout = tmp_dir / "lit.json"
    cmd = [
        sys.executable,
        "tools/v4_oracles/run_lit.py",
        "--bin",
        str(check_bin),
        "-j",
        str(jobs),
        "--json-out",
        str(jout),
    ]
    rc, out, err, dt = _run_cmd(cmd, timeout=300.0)
    if not jout.is_file():
        sys.stderr.write((out + "\n" + err)[-1500:])
        return StepResult("lit_suite", "FAIL", rc or 1, dt, f"no JSON report (rc={rc})", cmd)
    report = json.loads(jout.read_text(encoding="utf-8"))
    st = report.get("summary", {})
    fail_cats = st.get("failure_categories", {})
    crashes = int(fail_cats.get("checker_crash", 0))
    invalid_json = int(fail_cats.get("invalid_json", 0))
    passed = int(st.get("pass", 0))
    executed = int(st.get("executed", 0))
    rate = float(st.get("pass_rate", 0.0)) * 100.0
    ok = rc == 0 and crashes == 0 and invalid_json == 0
    summary = (
        f"pass={passed}/{executed} ({rate:.2f}%) crashes={crashes} invalid_json={invalid_json}"
    )
    return StepResult("lit_suite", "PASS" if ok else "FAIL", rc, dt, summary, cmd, st)


def step_lsp_replayer(tmp_dir: Path, lsp_bin: Path) -> StepResult:
    jout = tmp_dir / "lsp_replayer.json"
    cmd = [
        sys.executable,
        "tools/v4_oracles/lsp_replayer.py",
        "--bin",
        str(lsp_bin),
        "--json-out",
        str(jout),
    ]
    rc, out, err, dt = _run_cmd(cmd, timeout=180.0)
    if not jout.is_file():
        sys.stderr.write((out + "\n" + err)[-1500:])
        return StepResult("lsp_replayer", "FAIL", rc or 1, dt, f"no JSON report (rc={rc})", cmd)
    payload = json.loads(jout.read_text(encoding="utf-8"))
    passed = int(payload.get("passed", 0))
    failed = int(payload.get("failed", -1))
    skipped = int(payload.get("skipped", 0))
    ok = rc == 0 and failed == 0 and passed >= 12
    summary = f"pass={passed} fail={failed} skip={skipped}"
    return StepResult(
        "lsp_replayer",
        "PASS" if ok else "FAIL",
        rc,
        dt,
        summary,
        cmd,
        {"passed": passed, "failed": failed, "skipped": skipped},
    )


def step_fuzz(name: str, script_rel: str) -> StepResult:
    script = REPO_ROOT / script_rel
    if not script.is_file():
        return StepResult(name, "SKIP", 0, 0.0, f"{script_rel} not present")
    cmd = [sys.executable, script_rel, "--smoke"]
    rc, out, err, dt = _run_cmd(cmd, timeout=300.0)
    if rc != 0:
        sys.stderr.write((out + "\n" + err)[-2000:])
    last_line = next(
        (ln.strip() for ln in reversed(out.splitlines()) if ln.strip()),
        f"rc={rc}",
    )
    return StepResult(name, "PASS" if rc == 0 else "FAIL", rc, dt, last_line[:120], cmd)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Unified CI runner for mo-lsp v4")
    parser.add_argument("--skip-build", action="store_true", help="Skip tools/v4_build.py")
    parser.add_argument(
        "--skip-slow",
        action="store_true",
        help="Skip full kernels corpus (checks stdlib,max,motoml,mnist) and standalone golden dump",
    )
    parser.add_argument(
        "--release",
        action="store_true",
        help="Build release -O3 binaries via tools/v4_build.py --all --release",
    )
    parser.add_argument("--bin-check", type=Path, default=REPO_ROOT / "bin" / "mo-check-v4")
    parser.add_argument("--bin-lsp", type=Path, default=REPO_ROOT / "bin" / "mo-lsp-v4")
    parser.add_argument("--golden", type=Path, default=REPO_ROOT / ".cache" / "std_golden.json")
    parser.add_argument(
        "--golden-candidate",
        type=Path,
        default=None,
        help="Optional pre-dumped std.mojoc golden candidate JSON",
    )
    parser.add_argument("-j", "--jobs", type=int, default=4, help="Parallel jobs for run_lit.py")
    parser.add_argument(
        "--corpus-jobs",
        type=int,
        default=None,
        help="Optional -j N passed to test_kernels_corpus.py",
    )
    parser.add_argument(
        "--strict-warnings",
        action="store_true",
        help="Pass --strict-warnings to lint_v4.py",
    )
    parser.add_argument(
        "--format-check",
        action="store_true",
        help="Pass --format-check to lint_v4.py",
    )
    parser.add_argument("--json-out", type=Path, default=None, help="Write JSON CI report")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    t_start = time.monotonic()
    steps: list[StepResult] = []

    with tempfile.TemporaryDirectory(prefix="mo_v4_ci_") as td:
        tmp_dir = Path(td)
        cand_path = args.golden_candidate or (tmp_dir / "std_candidate.json")

        def record(res: StepResult) -> StepResult:
            steps.append(res)
            _print_step(res)
            return res

        record(step_lint(tmp_dir, args.strict_warnings, args.format_check))
        build_res = record(step_build(args.release, args.skip_build))

        if build_res.status == "FAIL":
            print("Aborting remaining steps because build failed.", file=sys.stderr)
        else:
            record(step_unit_tests(cand_path, args.skip_slow))
            record(step_mojodoc_golden(tmp_dir, args.golden, cand_path, args.skip_slow))

            if not args.bin_check.is_file():
                record(
                    StepResult(
                        "binary_checks",
                        "FAIL",
                        2,
                        0.0,
                        f"checker binary not found: {args.bin_check}",
                    )
                )
            else:
                record(step_corpora(tmp_dir, args.bin_check, args.skip_slow, args.corpus_jobs))
                record(
                    step_selfhost(
                        "selfhost_mo_v4",
                        args.bin_check,
                        ["src", "third_party/perno"],
                        "src/mo_v4",
                    )
                )
                record(
                    step_selfhost(
                        "selfhost_mo_check",
                        args.bin_check,
                        ["src"],
                        "src/mo_check",
                    )
                )
                record(step_lifetimes(tmp_dir, args.bin_check))
                record(step_lit(tmp_dir, args.bin_check, args.jobs))

            if not args.bin_lsp.is_file():
                record(
                    StepResult(
                        "lsp_replayer",
                        "FAIL",
                        2,
                        0.0,
                        f"LSP binary not found: {args.bin_lsp}",
                    )
                )
            else:
                record(step_lsp_replayer(tmp_dir, args.bin_lsp))

            record(step_fuzz("fuzz_inc_batch", "tests/v4/fuzz/run_inc_batch_fuzz.py"))
            record(step_fuzz("fuzz_grammar", "tests/v4/fuzz/run_grammar_fuzz.py"))

    total_wall = round(time.monotonic() - t_start, 3)
    passed = sum(1 for s in steps if s.status == "PASS")
    failed = sum(1 for s in steps if s.status == "FAIL")
    skipped = sum(1 for s in steps if s.status == "SKIP")
    print("=" * 72)
    print(f"v4 CI summary: {passed} PASS, {failed} FAIL, {skipped} SKIP in {total_wall:.2f}s")

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "wall_time_s": total_wall,
            "summary": {
                "total": len(steps),
                "pass": passed,
                "fail": failed,
                "skip": skipped,
            },
            "steps": [s.to_dict() for s in steps],
        }
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    return 1 if failed > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
