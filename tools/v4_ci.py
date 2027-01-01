#!/usr/bin/env python3
"""Unified CI entrypoint for `mo-lsp` v4.

Runs:
  1. `tests/v4/invariants/lint_v4.py` (`--skip-codegen` in self-contained mode
     or when `modular` include/lib dirs are absent)
  1b. `tests/v4/conformance/test_oracles_unit.py` (Python oracle/harness unit tests)
  2. `tools/v4_build.py --all` (or `--release`; skipped with `--skip-build`)
  3. `tools/v4_test.py` (supports `--unit-timeout`, `--unit-shard`, `--skip-unit`;
     sets `MO_V4_DUMP_GOLDEN_OUT` for step 4)
  4. `tools/v4_oracles/mojodoc_golden.py compare` against `.cache/std_golden.json`
     (auto-extracts golden from `mojo doc` if missing; asserts `golden > 0`,
     `candidate > 0`, `missing == 0`, `extra == 0`)
  5. `tests/v4/conformance/test_kernels_corpus.py --with-sibling-deps`
     (skipped in `--self-contained` or when `--modular-dir` is absent)
  6. Self-host `bin/mo-check -I src -I third_party/perno src/mo_v4` (0 errors)
  7. `tests/v4/conformance/test_lifetimes_suite.py` (0 positive FPs, 0 crashes;
     runs `tier1_f15..tier1_f18` in `--self-contained` mode)
  8. `tools/v4_oracles/run_lit.py -j 4` (skipped in `--self-contained` or when
     `--modular-dir` is absent; asserts `checker_crash == 0`, `invalid_json == 0`)
  9. `tests/v4/conformance/test_lsp_parity.py`
 10. `tools/v4_oracles/lsp_diff.py --v4 <bin_lsp>` (`DIVERGE=0`, `V4_FAIL=0`)
 11. `tools/v4_oracles/lsp_replayer.py --bin <bin_lsp>` (skipped in
     `--self-contained` or when `--modular-dir` is absent)
 12. `tests/v4/fuzz/run_inc_batch_fuzz.py --smoke --skip-unit`
 13. `tests/v4/fuzz/run_grammar_fuzz.py --smoke`
"""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
ZERO_ERROR_CORPORA = ("stdlib", "max", "kernels", "motoml", "mnist")
LOCAL_LIFETIME_SUITES = "tier1_f15,tier1_f16,tier1_f17,tier1_f18"
DEFAULT_MODULAR_DIR = "/home/antigravity/deps/modular"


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


def _has_modular_dir(modular_dir: Path) -> bool:
    return modular_dir.is_dir() and (modular_dir / "Mojo").is_dir()


def _has_modular_codegen(modular_dir: Path) -> bool:
    return (modular_dir / "Mojo" / "include" / "Mojo").is_dir() and (
        modular_dir / "Mojo" / "lib"
    ).is_dir()


def _has_modular_parser_tests(modular_dir: Path) -> bool:
    return (modular_dir / "Mojo" / "test" / "mojo-parser").is_dir()


def _has_modular_lsp_tests(modular_dir: Path) -> bool:
    return (modular_dir / "Mojo" / "test" / "mojo-lsp-server").is_dir()


def _child_env(modular_dir: Path) -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["MO_V4_MODULAR_DIR"] = str(modular_dir)
    return env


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
            encoding="utf-8",
            errors="replace",
            check=False,
            timeout=timeout,
        )
        return proc.returncode, proc.stdout, proc.stderr, time.monotonic() - t0
    except subprocess.TimeoutExpired as exc:
        out = (
            exc.stdout.decode("utf-8", errors="replace")
            if isinstance(exc.stdout, bytes)
            else (exc.stdout or "")
        )
        err = (
            exc.stderr.decode("utf-8", errors="replace")
            if isinstance(exc.stderr, bytes)
            else (exc.stderr or "")
        )
        return -9, out, err + f"\n[v4_ci] timeout after {timeout}s", time.monotonic() - t0


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _load_json_report(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        return None, f"invalid JSON ({exc})"
    if not isinstance(data, dict):
        return None, f"expected JSON object, got {type(data).__name__}"
    return data, None


def _print_step(res: StepResult) -> None:
    print(f"[{res.status:4s}] {res.name:<22} ({res.wall_s:6.2f}s)  {res.summary}", flush=True)


def step_lint(
    tmp_dir: Path,
    strict_warnings: bool,
    format_check: bool,
    *,
    skip_codegen: bool,
    env: dict[str, str],
) -> StepResult:
    jout = tmp_dir / "lint_v4.json"
    cmd = [sys.executable, "tests/v4/invariants/lint_v4.py", "--json-out", str(jout)]
    if skip_codegen:
        cmd.append("--skip-codegen")
    if strict_warnings:
        cmd.append("--strict-warnings")
    if format_check:
        cmd.append("--format-check")
    rc, out, err, dt = _run_cmd(cmd, env=env, timeout=180.0)
    metrics: dict[str, Any] = {}
    if not jout.is_file():
        if rc != 0:
            tail = (out + "\n" + err).strip().splitlines()[-12:]
            sys.stderr.write("\n".join(tail) + "\n")
        summary = f"no JSON report (rc={rc})"
        if skip_codegen:
            summary += " (skip-codegen)"
        return StepResult("lint_v4", "FAIL", rc or 1, dt, summary, cmd)
    data, jerr = _load_json_report(jout)
    if jerr is not None or data is None:
        summary = f"{jerr} (skip-codegen)" if skip_codegen else str(jerr)
        return StepResult("lint_v4", "FAIL", rc or 1, dt, summary, cmd)
    raw_summary = data.get("summary")
    if not isinstance(raw_summary, dict):
        summary = "missing JSON summary (skip-codegen)" if skip_codegen else "missing JSON summary"
        return StepResult("lint_v4", "FAIL", rc or 1, dt, summary, cmd)
    metrics = raw_summary
    raw_hard_fail = metrics.get("hard_fail")
    hard_fail = raw_hard_fail if _is_strict_int(raw_hard_fail) else -1
    summary = (
        f"pass={metrics.get('pass', '?')} warn={metrics.get('warn', '?')} "
        f"hard_fail={metrics.get('hard_fail', '?')}"
    )
    if skip_codegen:
        summary += " (skip-codegen)"
    ok = rc == 0 and hard_fail == 0
    if not ok and (out or err):
        tail = (out + "\n" + err).strip().splitlines()[-12:]
        sys.stderr.write("\n".join(tail) + "\n")
    return StepResult("lint_v4", "PASS" if ok else "FAIL", rc, dt, summary, cmd, metrics)


def step_oracles_unit(env: dict[str, str]) -> StepResult:
    cmd = [
        sys.executable,
        "-m",
        "unittest",
        "-v",
        "tests/v4/conformance/test_oracles_unit.py",
    ]
    rc, out, err, dt = _run_cmd(cmd, env=env, timeout=120.0)
    combined = out + "\n" + err
    m = re.search(r"Ran\s+(\d+)\s+tests?\s+in\b", combined)
    ran_n = int(m.group(1)) if m else 0
    ok = rc == 0 and ran_n > 0
    if ok:
        summary = f"passed={ran_n}/{ran_n}"
    else:
        tail = combined.strip().splitlines()[-12:]
        if tail:
            sys.stderr.write("\n".join(tail) + "\n")
        summary = f"rc={rc} ran={ran_n}"
    return StepResult(
        "oracles_unit",
        "PASS" if ok else "FAIL",
        rc if (rc != 0 or ok) else 1,
        dt,
        summary,
        cmd,
        {"tests": ran_n},
    )


def step_build(release: bool, skip_build: bool, env: dict[str, str]) -> StepResult:
    if skip_build:
        return StepResult("build", "SKIP", 0, 0.0, "--skip-build specified")
    cmd = [sys.executable, "tools/v4_build.py", "--all"]
    if release:
        cmd.append("--release")
    rc, out, err, dt = _run_cmd(cmd, env=env, timeout=600.0)
    if rc != 0:
        sys.stderr.write((out + "\n" + err)[-2000:])
    opt_label = "-O3" if release else "-O2"
    summary = f"mo-check + mo-lsp + mo-fmt ({opt_label} --Werror)" if rc == 0 else f"build failed (rc={rc})"
    return StepResult("build", "PASS" if rc == 0 else "FAIL", rc, dt, summary, cmd, {"opt": opt_label})


def step_unit_tests(
    golden_candidate: Path,
    *,
    unit_timeout: float,
    unit_shard: str,
    skip_unit: bool,
    base_env: dict[str, str],
) -> StepResult:
    if skip_unit:
        return StepResult("unit_tests", "SKIP", 0, 0.0, "--skip-unit specified")
    env = base_env.copy()
    env["MO_V4_DUMP_GOLDEN_OUT"] = str(golden_candidate)
    cmd = [sys.executable, "tools/v4_test.py"]
    if unit_shard:
        cmd.extend(["--shard", unit_shard])
    rc, out, err, dt = _run_cmd(cmd, env=env, timeout=unit_timeout)
    summary_line = next(
        (ln.strip() for ln in reversed(out.splitlines()) if ln.strip().startswith("v4 unit tests:")),
        "",
    )
    m = re.search(r"v4 unit tests:\s+(\d+)/(\d+)\s+passed\b", summary_line)
    passed_n = int(m.group(1)) if m else 0
    total_n = int(m.group(2)) if m else 0
    ok = rc == 0 and m is not None and passed_n > 0 and passed_n == total_n
    if summary_line:
        display = summary_line
    elif "No matching v4 unit tests found." in out:
        display = "no matching v4 unit tests found"
    else:
        display = f"rc={rc} (missing unit test summary)"
    if unit_shard and summary_line:
        display = f"[shard {unit_shard}] {display}"
    if not ok:
        sys.stderr.write((out + "\n" + err)[-2000:])
    metrics = {"passed": passed_n, "total": total_n} if m else {}
    return StepResult("unit_tests", "PASS" if ok else "FAIL", rc, dt, display, cmd, metrics)


def step_mojodoc_golden(
    tmp_dir: Path,
    golden_path: Path,
    candidate_path: Path,
    *,
    skip_slow: bool,
    base_env: dict[str, str],
) -> StepResult:
    extract_s = 0.0
    if not golden_path.is_file():
        golden_existed = golden_path.exists() or golden_path.is_symlink()
        golden_path.parent.mkdir(parents=True, exist_ok=True)
        ext_cmd = [
            sys.executable,
            "tools/v4_oracles/mojodoc_golden.py",
            "extract",
            "-o",
            str(golden_path),
        ]
        rc_e, out_e, err_e, extract_s = _run_cmd(ext_cmd, env=base_env, timeout=180.0)
        if rc_e != 0 or not golden_path.is_file():
            if not golden_existed and (golden_path.is_file() or golden_path.is_symlink()):
                try:
                    golden_path.unlink(missing_ok=True)
                except OSError:
                    pass
            sys.stderr.write((out_e + "\n" + err_e)[-1500:])
            return StepResult(
                "mojodoc_golden",
                "FAIL",
                rc_e or 1,
                extract_s,
                f"failed to extract golden via mojo doc (rc={rc_e})",
                ext_cmd,
            )
        if not golden_existed:
            golden_data, gerr = _load_json_report(golden_path)
            if gerr is not None or golden_data is None or not golden_data:
                try:
                    golden_path.unlink(missing_ok=True)
                except OSError:
                    pass
                return StepResult(
                    "mojodoc_golden",
                    "FAIL",
                    1,
                    extract_s,
                    f"auto-extracted golden invalid ({gerr or 'empty JSON'})",
                    ext_cmd,
                )

    dump_s = 0.0
    if not candidate_path.is_file():
        if skip_slow:
            return StepResult(
                "mojodoc_golden",
                "SKIP",
                0,
                extract_s,
                "--skip-slow and no candidate JSON produced",
            )
        env = base_env.copy()
        env["MO_V4_DUMP_GOLDEN_OUT"] = str(candidate_path)
        dump_cmd = [sys.executable, "tools/v4_test.py", "--filter", "test_mojoc_lower"]
        rc_d, out_d, err_d, dump_s = _run_cmd(dump_cmd, env=env, timeout=300.0)
        if rc_d != 0 or not candidate_path.is_file():
            sys.stderr.write((out_d + "\n" + err_d)[-1500:])
            return StepResult(
                "mojodoc_golden",
                "FAIL",
                rc_d or 1,
                extract_s + dump_s,
                "failed to dump std.mojoc candidate JSON via test_mojoc_lower",
                dump_cmd,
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
    rc, out, err, cmp_s = _run_cmd(cmd, env=base_env, timeout=120.0)
    total_s = extract_s + dump_s + cmp_s
    if not jout.is_file():
        sys.stderr.write((out + "\n" + err)[-1500:])
        return StepResult(
            "mojodoc_golden",
            "FAIL",
            rc or 1,
            total_s,
            f"compare produced no JSON (rc={rc})",
            cmd,
        )

    report, jerr = _load_json_report(jout)
    if jerr is not None or report is None:
        return StepResult("mojodoc_golden", "FAIL", rc or 1, total_s, str(jerr), cmd)
    totals = report.get("totals")
    if not isinstance(totals, dict):
        return StepResult("mojodoc_golden", "FAIL", rc or 1, total_s, "missing JSON totals", cmd)
    required_totals = ("golden", "candidate", "matched", "missing", "extra", "mismatched")
    bad_totals = [k for k in required_totals if not _is_strict_int(totals.get(k))]
    if bad_totals:
        return StepResult(
            "mojodoc_golden",
            "FAIL",
            rc or 1,
            total_s,
            f"invalid JSON totals for keys: {', '.join(bad_totals)}",
            cmd,
        )
    golden_n = totals["golden"]
    cand_n = totals["candidate"]
    matched = totals["matched"]
    missing = totals["missing"]
    extra = totals["extra"]
    mismatched = totals["mismatched"]
    if "exact_match_pct" in report:
        raw_exact_pct = report["exact_match_pct"]
        if (
            not isinstance(raw_exact_pct, (int, float))
            or isinstance(raw_exact_pct, bool)
            or not math.isfinite(raw_exact_pct)
        ):
            return StepResult(
                "mojodoc_golden",
                "FAIL",
                rc or 1,
                total_s,
                f"invalid JSON exact_match_pct: {raw_exact_pct!r}",
                cmd,
            )
        exact_pct = float(raw_exact_pct)
    else:
        exact_pct = (100.0 * matched / golden_n) if golden_n > 0 else 0.0

    # Gate on valid non-empty comparison with zero missing and zero extra stdlib
    # entries; `compare` exits 1 whenever `mismatched > 0`, which we track here.
    ok = (
        rc in (0, 1)
        and golden_n > 0
        and cand_n > 0
        and matched >= 0
        and mismatched >= 0
        and missing == 0
        and extra == 0
    )
    summary = (
        f"exact={exact_pct:.2f}% matched={matched}/{golden_n} "
        f"missing={missing} extra={extra} mismatched={mismatched}"
    )
    if extract_s > 0.0:
        summary += " (auto-extracted)"
    return StepResult(
        "mojodoc_golden",
        "PASS" if ok else "FAIL",
        rc,
        total_s,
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
    *,
    self_contained: bool,
    modular_dir: Path,
    env: dict[str, str],
) -> StepResult:
    if self_contained:
        return StepResult("corpora", "SKIP", 0, 0.0, "--self-contained specified")
    if not _has_modular_dir(modular_dir):
        return StepResult("corpora", "SKIP", 0, 0.0, f"modular dir absent: {modular_dir}")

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
    rc, out, err, dt = _run_cmd(cmd, env=env, timeout=900.0)
    if not jout.is_file():
        sys.stderr.write((out + "\n" + err)[-2000:])
        return StepResult("corpora", "FAIL", rc or 1, dt, f"no JSON report (rc={rc})", cmd)

    payload, jerr = _load_json_report(jout)
    if jerr is not None or payload is None:
        return StepResult("corpora", "FAIL", rc or 1, dt, str(jerr), cmd)
    results = payload.get("results")
    if (
        not isinstance(results, list)
        or len(results) == 0
        or not all(isinstance(r, dict) and isinstance(r.get("name"), str) for r in results)
    ):
        return StepResult(
            "corpora",
            "FAIL",
            rc or 1,
            dt,
            "empty or invalid corpora results",
            cmd,
        )
    crashed = [r["name"] for r in results if r.get("crashed")]
    bad_zero = [
        f"{r['name']}={r.get('errors')}"
        for r in results
        if r.get("name") in ZERO_ERROR_CORPORA
        and (not _is_strict_int(r.get("errors")) or r["errors"] != 0)
    ]
    mostra_info = next((r for r in results if r.get("name") == "mostra"), None)
    parts = [
        f"{r['name']}:{r.get('errors')}e/{r.get('warnings')}w"
        for r in results
        if r.get("name") != "mostra"
    ]
    if mostra_info is not None:
        parts.append(f"mostra:{mostra_info.get('errors')}e(info)")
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


def step_selfhost(
    name: str,
    check_bin: Path,
    include_roots: list[str],
    target: str,
    env: dict[str, str],
) -> StepResult:
    cmd = [str(check_bin)]
    for root in include_roots:
        cmd.extend(["-I", root])
    cmd.extend(["--output-format", "json", target])
    rc, out, err, dt = _run_cmd(cmd, env=env, timeout=300.0)
    if rc < 0:
        return StepResult(name, "FAIL", rc, dt, f"crashed with signal {-rc}", cmd)
    try:
        payload = json.loads(out)
    except (json.JSONDecodeError, ValueError) as exc:
        return StepResult(name, "FAIL", rc or 1, dt, f"invalid JSON ({exc}): {err[:160]}", cmd)
    if not isinstance(payload, dict):
        return StepResult(
            name,
            "FAIL",
            rc or 1,
            dt,
            f"expected JSON object, got {type(payload).__name__}",
            cmd,
        )
    st = payload.get("summary")
    if not isinstance(st, dict):
        return StepResult(name, "FAIL", rc or 1, dt, "missing JSON summary", cmd)
    raw_errors = st.get("errors")
    raw_warnings = st.get("warnings")
    errors = raw_errors if _is_strict_int(raw_errors) else -1
    warnings = raw_warnings if _is_strict_int(raw_warnings) else -1
    raw_files = st.get("files", st.get("files_checked", 0))
    files = raw_files if _is_strict_int(raw_files) else 0
    ok = rc == 0 and errors == 0 and warnings == 0
    return StepResult(
        name,
        "PASS" if ok else "FAIL",
        rc,
        dt,
        f"files={files} errors={errors} warnings={warnings}",
        cmd,
        {"files": files, "errors": errors, "warnings": warnings},
    )


def step_lifetimes(
    tmp_dir: Path,
    check_bin: Path,
    *,
    self_contained: bool,
    modular_dir: Path,
    env: dict[str, str],
) -> StepResult:
    jout = tmp_dir / "lifetimes.json"
    cmd = [
        sys.executable,
        "tests/v4/conformance/test_lifetimes_suite.py",
        "--bin",
        str(check_bin),
        "--modular-dir",
        str(modular_dir),
        "--json-out",
        str(jout),
    ]
    if self_contained or not _has_modular_parser_tests(modular_dir):
        cmd.extend(["--suites", LOCAL_LIFETIME_SUITES])
    rc, out, err, dt = _run_cmd(cmd, env=env, timeout=300.0)
    if not jout.is_file():
        sys.stderr.write((out + "\n" + err)[-1500:])
        return StepResult("lifetimes_suite", "FAIL", rc or 1, dt, f"no JSON report (rc={rc})", cmd)
    report, jerr = _load_json_report(jout)
    if jerr is not None or report is None:
        return StepResult("lifetimes_suite", "FAIL", rc or 1, dt, str(jerr), cmd)
    st = report.get("summary")
    if not isinstance(st, dict):
        return StepResult("lifetimes_suite", "FAIL", rc or 1, dt, "missing JSON summary", cmd)
    if rc == 0 and st.get("all_skipped") is True:
        return StepResult(
            "lifetimes_suite",
            "SKIP",
            0,
            dt,
            "all_skipped=True (external suites unavailable)",
            cmd,
            st,
        )
    raw_pos_fp = st.get("positive_false_positives")
    raw_crashes = st.get("crashes")
    raw_det = st.get("file_level_detected", 0)
    raw_neg = st.get("negative_fixtures", 0)
    raw_total = st.get("total_fixtures", 0)
    pos_fp = raw_pos_fp if _is_strict_int(raw_pos_fp) else -1
    crashes = raw_crashes if _is_strict_int(raw_crashes) else -1
    det = raw_det if _is_strict_int(raw_det) else 0
    neg = raw_neg if _is_strict_int(raw_neg) else 0
    total_fixtures = raw_total if _is_strict_int(raw_total) else 0
    life_oracle = st.get("lifetime_oracle")
    raw_ls = life_oracle.get("line_sev_recall", 0.0) if isinstance(life_oracle, dict) else 0.0
    life_ls = (
        float(raw_ls)
        if isinstance(raw_ls, (int, float)) and not isinstance(raw_ls, bool)
        else 0.0
    )
    # Gate explicitly on JSON counts (script exits 0 even when pos_fp > 0).
    ok = rc == 0 and (total_fixtures > 0 or neg > 0) and pos_fp == 0 and crashes == 0
    summary = (
        f"neg_files={det}/{neg} life_line_sev={life_ls:.3f} "
        f"pos_fp={pos_fp} crashes={crashes}"
    )
    return StepResult("lifetimes_suite", "PASS" if ok else "FAIL", rc, dt, summary, cmd, st)


def step_lit(
    tmp_dir: Path,
    check_bin: Path,
    jobs: int,
    *,
    self_contained: bool,
    modular_dir: Path,
    env: dict[str, str],
) -> StepResult:
    if self_contained:
        return StepResult("lit_suite", "SKIP", 0, 0.0, "--self-contained specified")
    if not _has_modular_parser_tests(modular_dir):
        return StepResult("lit_suite", "SKIP", 0, 0.0, f"mojo-parser tests absent under {modular_dir}")

    jout = tmp_dir / "lit.json"
    cmd = [
        sys.executable,
        "tools/v4_oracles/run_lit.py",
        "--bin",
        str(check_bin),
        "--modular-dir",
        str(modular_dir),
        "-j",
        str(jobs),
        "--json-out",
        str(jout),
    ]
    rc, out, err, dt = _run_cmd(cmd, env=env, timeout=300.0)
    if not jout.is_file():
        sys.stderr.write((out + "\n" + err)[-1500:])
        return StepResult("lit_suite", "FAIL", rc or 1, dt, f"no JSON report (rc={rc})", cmd)
    report, jerr = _load_json_report(jout)
    if jerr is not None or report is None:
        return StepResult("lit_suite", "FAIL", rc or 1, dt, str(jerr), cmd)
    st = report.get("summary")
    if not isinstance(st, dict):
        return StepResult("lit_suite", "FAIL", rc or 1, dt, "missing JSON summary", cmd)
    fail_cats = st.get("failure_categories")
    if not isinstance(fail_cats, dict):
        return StepResult(
            "lit_suite",
            "FAIL",
            rc or 1,
            dt,
            "missing JSON failure_categories",
            cmd,
        )
    raw_crashes = fail_cats.get("checker_crash", 0)
    raw_invalid = fail_cats.get("invalid_json", 0)
    raw_passed = st.get("pass", 0)
    raw_executed = st.get("executed")
    crashes = raw_crashes if _is_strict_int(raw_crashes) else -1
    invalid_json = raw_invalid if _is_strict_int(raw_invalid) else -1
    passed = raw_passed if _is_strict_int(raw_passed) else -1
    executed = raw_executed if _is_strict_int(raw_executed) else 0
    raw_rate = st.get("pass_rate", 0.0)
    rate = (
        float(raw_rate) * 100.0
        if isinstance(raw_rate, (int, float)) and not isinstance(raw_rate, bool)
        else 0.0
    )
    # Gate explicitly on JSON failure_categories (run_lit.py exits 0 unconditionally).
    ok = (
        rc == 0
        and executed > 0
        and passed >= 0
        and crashes == 0
        and invalid_json == 0
    )
    summary = (
        f"pass={passed}/{executed} ({rate:.2f}%) crashes={crashes} invalid_json={invalid_json}"
    )
    return StepResult("lit_suite", "PASS" if ok else "FAIL", rc, dt, summary, cmd, st)


def step_lsp_parity(env: dict[str, str]) -> StepResult:
    cmd = [sys.executable, "tests/v4/conformance/test_lsp_parity.py"]
    rc, out, err, dt = _run_cmd(cmd, env=env, timeout=180.0)
    pass_lines = [ln.strip() for ln in out.splitlines() if ln.strip().startswith("[PASS]")]
    if rc != 0 or "[FAIL]" in out or "Traceback" in out or "[FAIL]" in err or "Traceback" in err:
        sys.stderr.write((out + "\n" + err)[-2000:])
        fail_line = next(
            (ln.strip() for ln in (out + "\n" + err).splitlines() if "[FAIL]" in ln),
            "",
        )
        last_line = fail_line or next(
            (ln.strip() for ln in reversed((err + "\n" + out).splitlines()) if ln.strip()),
            f"rc={rc}",
        )
        return StepResult("lsp_parity", "FAIL", rc or 1, dt, last_line[:120], cmd, {"passed": len(pass_lines)})
    passed = len(pass_lines)
    if passed <= 0:
        return StepResult(
            "lsp_parity",
            "FAIL",
            rc or 1,
            dt,
            "passed=0 (no parity checks reported)",
            cmd,
            {"passed": 0},
        )
    summary = f"passed={passed}"
    return StepResult("lsp_parity", "PASS", rc, dt, summary, cmd, {"passed": passed})


def step_lsp_diff(lsp_bin: Path, env: dict[str, str]) -> StepResult:
    cmd = [
        sys.executable,
        "tools/v4_oracles/lsp_diff.py",
        "--v4",
        str(lsp_bin),
        "--json",
    ]
    rc, out, err, dt = _run_cmd(cmd, env=env, timeout=180.0)
    try:
        report = json.loads(out)
    except (json.JSONDecodeError, ValueError) as exc:
        sys.stderr.write((out + "\n" + err)[-2000:])
        return StepResult(
            "lsp_diff",
            "FAIL",
            rc or 1,
            dt,
            f"invalid JSON ({exc})",
            cmd,
        )
    if not isinstance(report, dict):
        return StepResult(
            "lsp_diff",
            "FAIL",
            rc or 1,
            dt,
            f"expected JSON object, got {type(report).__name__}",
            cmd,
        )
    counts = report.get("counts")
    if not isinstance(counts, dict):
        return StepResult("lsp_diff", "FAIL", rc or 1, dt, "missing JSON counts", cmd)
    raw_match = counts.get("MATCH", 0)
    raw_unsup = counts.get("UNSUPPORTED_UPSTREAM", 0)
    raw_div = counts.get("DIVERGE")
    raw_fail = counts.get("V4_FAIL")
    match = raw_match if _is_strict_int(raw_match) else -1
    unsup = raw_unsup if _is_strict_int(raw_unsup) else -1
    diverge = raw_div if _is_strict_int(raw_div) else -1
    v4_fail = raw_fail if _is_strict_int(raw_fail) else -1
    ok = (
        rc == 0
        and match > 0
        and unsup >= 0
        and diverge == 0
        and v4_fail == 0
    )
    summary = f"MATCH={match} UNSUPPORTED_UPSTREAM={unsup} DIVERGE={diverge} V4_FAIL={v4_fail}"
    if not ok:
        sys.stderr.write((err or "")[-1500:])
    return StepResult("lsp_diff", "PASS" if ok else "FAIL", rc, dt, summary, cmd, counts)


def step_lsp_replayer(
    tmp_dir: Path,
    lsp_bin: Path,
    *,
    self_contained: bool,
    modular_dir: Path,
    env: dict[str, str],
) -> StepResult:
    if self_contained:
        return StepResult("lsp_replayer", "SKIP", 0, 0.0, "--self-contained specified")
    if not _has_modular_lsp_tests(modular_dir):
        return StepResult(
            "lsp_replayer",
            "SKIP",
            0,
            0.0,
            f"mojo-lsp-server tests absent under {modular_dir}",
        )

    jout = tmp_dir / "lsp_replayer.json"
    cmd = [
        sys.executable,
        "tools/v4_oracles/lsp_replayer.py",
        "--bin",
        str(lsp_bin),
        "--json-out",
        str(jout),
    ]
    rc, out, err, dt = _run_cmd(cmd, env=env, timeout=180.0)
    if not jout.is_file():
        sys.stderr.write((out + "\n" + err)[-1500:])
        return StepResult("lsp_replayer", "FAIL", rc or 1, dt, f"no JSON report (rc={rc})", cmd)
    payload, jerr = _load_json_report(jout)
    if jerr is not None or payload is None:
        return StepResult("lsp_replayer", "FAIL", rc or 1, dt, str(jerr), cmd)
    raw_passed = payload.get("passed", 0)
    raw_failed = payload.get("failed")
    raw_skipped = payload.get("skipped", 0)
    passed = raw_passed if _is_strict_int(raw_passed) else -1
    failed = raw_failed if _is_strict_int(raw_failed) else -1
    skipped = raw_skipped if _is_strict_int(raw_skipped) else 0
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


def step_fuzz(
    name: str,
    script_rel: str,
    extra_args: list[str],
    env: dict[str, str],
) -> StepResult:
    script = REPO_ROOT / script_rel
    if not script.is_file():
        return StepResult(name, "SKIP", 0, 0.0, f"{script_rel} not present")
    cmd = [sys.executable, script_rel, "--smoke", *extra_args]
    rc, out, err, dt = _run_cmd(cmd, env=env, timeout=300.0)
    summary_line = next(
        (ln.strip() for ln in reversed(out.splitlines()) if "SUMMARY" in ln),
        "",
    )
    m_crashes = re.search(r"\bcrashes=(\d+)\b", summary_line)
    m_timeouts = re.search(r"\btimeouts=(\d+)\b", summary_line)
    crashes = int(m_crashes.group(1)) if m_crashes else -1
    timeouts = int(m_timeouts.group(1)) if m_timeouts else -1
    ok = rc == 0 and bool(summary_line) and crashes == 0 and timeouts == 0
    if not ok:
        sys.stderr.write((out + "\n" + err)[-2000:])
    display = summary_line or next(
        (ln.strip() for ln in reversed(out.splitlines()) if ln.strip()),
        f"rc={rc} (missing SUMMARY)",
    )
    return StepResult(name, "PASS" if ok else "FAIL", rc, dt, display[:120], cmd)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Unified CI runner for mo-lsp v4")
    parser.add_argument(
        "--self-contained",
        action="store_true",
        help="Run self-contained repo CI only (skip external modular corpora/lit/replayer)",
    )
    parser.add_argument(
        "--modular-dir",
        type=Path,
        default=Path((os.environ.get("MO_V4_MODULAR_DIR") or "").strip() or DEFAULT_MODULAR_DIR),
        help="Path to modular sparse checkout (default: $MO_V4_MODULAR_DIR or /home/antigravity/deps/modular)",
    )
    parser.add_argument("--skip-build", action="store_true", help="Skip tools/v4_build.py")
    parser.add_argument(
        "--skip-slow",
        action="store_true",
        help="Skip full kernels corpus (checks stdlib,max,motoml,mnist) and standalone golden dump",
    )
    parser.add_argument(
        "--skip-unit",
        action="store_true",
        help="Skip the unit_tests step (mojodoc_golden still dumps candidate if needed)",
    )
    parser.add_argument(
        "--unit-timeout",
        type=float,
        default=1800.0,
        help="Timeout in seconds for tools/v4_test.py (default: 1800.0)",
    )
    parser.add_argument(
        "--unit-shard",
        default="",
        help="Forward --shard K/N to tools/v4_test.py",
    )
    parser.add_argument(
        "--release",
        action="store_true",
        help="Build release -O3 binaries via tools/v4_build.py --all --release",
    )
    parser.add_argument("--bin-check", type=Path, default=REPO_ROOT / "bin" / "mo-check")
    parser.add_argument("--bin-lsp", type=Path, default=REPO_ROOT / "bin" / "mo-lsp")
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
    if not math.isfinite(args.unit_timeout) or args.unit_timeout <= 0:
        print(
            f"invalid --unit-timeout '{args.unit_timeout}': must be a finite number > 0",
            file=sys.stderr,
        )
        return 2

    modular_dir = args.modular_dir
    child_env = _child_env(modular_dir)
    skip_codegen = args.self_contained or not _has_modular_codegen(modular_dir)

    t_start = time.monotonic()
    steps: list[StepResult] = []

    with tempfile.TemporaryDirectory(prefix="mo_v4_ci_") as td:
        tmp_dir = Path(td)
        cand_path = args.golden_candidate or (tmp_dir / "std_candidate.json")

        def record(res: StepResult) -> StepResult:
            steps.append(res)
            _print_step(res)
            return res

        record(
            step_lint(
                tmp_dir,
                args.strict_warnings,
                args.format_check,
                skip_codegen=skip_codegen,
                env=child_env,
            )
        )
        record(step_oracles_unit(child_env))
        build_res = record(step_build(args.release, args.skip_build, child_env))

        if build_res.status == "FAIL":
            print("Aborting remaining steps because build failed.", file=sys.stderr)
        else:
            record(
                step_unit_tests(
                    cand_path,
                    unit_timeout=args.unit_timeout,
                    unit_shard=args.unit_shard,
                    skip_unit=args.skip_unit,
                    base_env=child_env,
                )
            )
            record(
                step_mojodoc_golden(
                    tmp_dir,
                    args.golden,
                    cand_path,
                    skip_slow=args.skip_slow,
                    base_env=child_env,
                )
            )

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
                record(
                    step_corpora(
                        tmp_dir,
                        args.bin_check,
                        args.skip_slow,
                        args.corpus_jobs,
                        self_contained=args.self_contained,
                        modular_dir=modular_dir,
                        env=child_env,
                    )
                )
                record(
                    step_selfhost(
                        "selfhost_mo_v4",
                        args.bin_check,
                        ["src", "third_party/perno"],
                        "src/mo_v4",
                        child_env,
                    )
                )
                record(
                    step_lifetimes(
                        tmp_dir,
                        args.bin_check,
                        self_contained=args.self_contained,
                        modular_dir=modular_dir,
                        env=child_env,
                    )
                )
                record(
                    step_lit(
                        tmp_dir,
                        args.bin_check,
                        args.jobs,
                        self_contained=args.self_contained,
                        modular_dir=modular_dir,
                        env=child_env,
                    )
                )

            if not args.bin_lsp.is_file():
                record(
                    StepResult(
                        "lsp_checks",
                        "FAIL",
                        2,
                        0.0,
                        f"LSP binary not found: {args.bin_lsp}",
                    )
                )
            else:
                record(step_lsp_parity(child_env))
                record(step_lsp_diff(args.bin_lsp, child_env))
                record(
                    step_lsp_replayer(
                        tmp_dir,
                        args.bin_lsp,
                        self_contained=args.self_contained,
                        modular_dir=modular_dir,
                        env=child_env,
                    )
                )

            record(
                step_fuzz(
                    "fuzz_inc_batch",
                    "tests/v4/fuzz/run_inc_batch_fuzz.py",
                    [
                        "--skip-unit",
                        "--lsp-bin",
                        str(args.bin_lsp),
                        "--check-bin",
                        str(args.bin_check),
                    ],
                    child_env,
                )
            )
            record(
                step_fuzz(
                    "fuzz_grammar",
                    "tests/v4/fuzz/run_grammar_fuzz.py",
                    ["--check-bin", str(args.bin_check)],
                    child_env,
                )
            )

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
