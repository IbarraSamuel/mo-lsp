#!/usr/bin/env python3
"""Differential test harness comparing bin/mo-check against pixi run mojo."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = Path(__file__).resolve().parent / "manifest.json"
MILESTONE_ORDER = {"M0": 0, "M1": 1, "M2": 2, "M3": 3, "M4": 4, "M5": 5}
BIN_CACHE_DIR = Path("/tmp/mo_check_bin_cache")
ORACLE_CACHE_PATH = BIN_CACHE_DIR / "diff_oracle.json"
ORACLE_CACHE_MAX_ENTRIES = 1000
DEFAULT_JOBS = max(1, min(6, os.cpu_count() or 4))


def _get_mojo_version(mojo_bin: str, env: dict[str, str]) -> str:
    proc = subprocess.run(
        [mojo_bin, "--version"],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.stdout.strip() if proc.returncode == 0 else "unknown"


def _load_oracle_cache(mojo_ver: str) -> dict[str, dict[str, object]]:
    if not ORACLE_CACHE_PATH.is_file():
        return {}
    try:
        data = json.loads(ORACLE_CACHE_PATH.read_text(encoding="utf-8"))
        if (
            not isinstance(data, dict)
            or data.get("mojo_version") != mojo_ver
            or not isinstance(data.get("entries"), dict)
        ):
            return {}
        return {
            k: v
            for k, v in data["entries"].items()
            if isinstance(k, str)
            and isinstance(v, dict)
            and isinstance(v.get("returncode"), int)
            and isinstance(v.get("stderr"), str)
        }
    except (OSError, json.JSONDecodeError):
        return {}


def _save_oracle_cache(
    mojo_ver: str, entries: dict[str, dict[str, object]]
) -> None:
    try:
        BIN_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        trimmed = dict(list(entries.items())[-ORACLE_CACHE_MAX_ENTRIES:])
        tmp_path = BIN_CACHE_DIR / f".diff_oracle.json.tmp.{os.getpid()}"
        tmp_path.write_text(
            json.dumps({"mojo_version": mojo_ver, "entries": trimmed}) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp_path, ORACLE_CACHE_PATH)
    except OSError:
        pass


def resolve_mojo_env() -> tuple[str, dict[str, str]]:
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    pixi_env = REPO_ROOT / ".pixi" / "envs" / "default"
    pixi_mojo = pixi_env / "bin" / "mojo"
    if pixi_mojo.is_file() and os.access(pixi_mojo, os.X_OK):
        env["PATH"] = f"{pixi_env / 'bin'}:{env.get('PATH', '')}"
        env["CONDA_PREFIX"] = str(pixi_env)
        env["MODULAR_HOME"] = str(pixi_env / "share" / "max")
        return str(pixi_mojo), env

    found = shutil.which("mojo", path=env.get("PATH"))
    if found:
        return found, env
    raise RuntimeError("unable to locate mojo binary (run 'pixi install' first)")


def validate_json_schema_v1(stdout: str, expected_exit: int) -> list[str]:
    errs: list[str] = []
    try:
        payload = json.loads(stdout)
    except json.JSONDecodeError as exc:
        return [f"invalid JSON output: {exc}: {stdout!r}"]

    if not isinstance(payload, dict):
        return [f"JSON root must be object, got {type(payload).__name__}"]
    if payload.get("schema_version") != 1:
        errs.append(f"schema_version != 1: {payload.get('schema_version')!r}")
    if payload.get("tool") != "mo-check":
        errs.append(f"tool != 'mo-check': {payload.get('tool')!r}")
    if payload.get("exit_code") != expected_exit:
        errs.append(
            f"exit_code {payload.get('exit_code')!r} != expected {expected_exit}"
        )

    summary = payload.get("summary")
    if not isinstance(summary, dict):
        errs.append("summary must be object")
    else:
        if not isinstance(summary.get("errors"), int) or isinstance(
            summary.get("errors"), bool
        ):
            errs.append("summary.errors must be int")
        if not isinstance(summary.get("warnings"), int) or isinstance(
            summary.get("warnings"), bool
        ):
            errs.append("summary.warnings must be int")

    if not isinstance(payload.get("diagnostics"), list):
        errs.append("diagnostics must be list")

    return errs


def main() -> int:
    parser = argparse.ArgumentParser(description="Run mo-check differential tests.")
    parser.add_argument(
        "--milestone",
        default="M0",
        choices=tuple(MILESTONE_ORDER.keys()),
        help="Active milestone for differential enforcement (default: M0)",
    )
    parser.add_argument(
        "--bin",
        default="bin/mo-check",
        help="Path to mo-check binary (default: bin/mo-check)",
    )
    parser.add_argument(
        "-j",
        "--jobs",
        type=int,
        default=DEFAULT_JOBS,
        help=f"Parallel worker threads (default: {DEFAULT_JOBS})",
    )
    parser.add_argument(
        "--no-oracle-cache",
        action="store_true",
        help="Bypass cached mojo oracle exit codes in /tmp/mo_check_bin_cache/diff_oracle.json",
    )
    parser.add_argument("-q", "--quiet", action="store_true", help="Quiet output")
    args = parser.parse_args()

    jobs = max(1, args.jobs)
    bin_path = Path(args.bin)
    if not bin_path.is_absolute():
        bin_path = REPO_ROOT / bin_path
    if not bin_path.is_file() or not os.access(bin_path, os.X_OK):
        print(f"error: mo-check binary not executable: {bin_path}", file=sys.stderr)
        return 1

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    mojo_bin, env = resolve_mojo_env()
    active_rank = MILESTONE_ORDER[args.milestone]

    use_cache = not args.no_oracle_cache
    mojo_ver = _get_mojo_version(mojo_bin, env) if use_cache else ""
    oracle_cache: dict[str, dict[str, object]] = (
        _load_oracle_cache(mojo_ver) if use_cache else {}
    )
    cache_lock = threading.Lock()
    cache_dirty = False
    # Cap concurrent `mojo build` oracle invocations to 4 for 8 GiB RAM safety.
    mojo_sem = threading.Semaphore(min(jobs, 4))

    def _run_mojo_oracle(src_path: Path, ll_out: Path) -> tuple[int, str]:
        nonlocal cache_dirty
        cache_key: str | None = None
        if use_cache and src_path.is_file():
            try:
                cache_key = hashlib.sha256(src_path.read_bytes()).hexdigest()
            except OSError:
                cache_key = None
        if cache_key is not None:
            with cache_lock:
                hit = oracle_cache.get(cache_key)
            if hit is not None:
                return int(hit["returncode"]), str(hit["stderr"])

        with mojo_sem:
            mojo_proc = subprocess.run(
                [mojo_bin, "build", "--emit", "llvm", str(src_path), "-o", str(ll_out)],
                cwd=REPO_ROOT,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
        rc = mojo_proc.returncode
        stderr_str = mojo_proc.stderr.strip()
        if cache_key is not None:
            with cache_lock:
                oracle_cache[cache_key] = {"returncode": rc, "stderr": stderr_str}
                cache_dirty = True
        return rc, stderr_str

    failures: list[str] = []
    passed = 0
    deferred = 0

    with tempfile.TemporaryDirectory(prefix="mo_check_diff_") as tmp_str:
        tmp_dir = Path(tmp_str)

        def _eval_fixture(item: tuple[int, dict]) -> tuple[str, str | None, str | None]:
            idx, fx = item
            fx_id = fx["id"]
            fx_path = REPO_ROOT / fx["path"]
            min_ms = fx["min_milestone"]
            expect_mojo = fx["expect_mojo_exit"]
            expect_mc = fx["expect_mo_check_exit"]

            if MILESTONE_ORDER[min_ms] > active_rank:
                # Skip expensive mojo oracle on deferred fixtures; run mo-check crash smoke only.
                mc_smoke = subprocess.run(
                    [str(bin_path), str(fx_path)],
                    cwd=REPO_ROOT,
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if mc_smoke.returncode < 0:
                    return (
                        "fail",
                        None,
                        f"[{fx_id}] mo-check crashed with signal {-mc_smoke.returncode}",
                    )
                return (
                    "deferred",
                    f"  DEFERRED {fx_id} (requires {min_ms}; mojo=skipped, mo-check smoke={mc_smoke.returncode})",
                    None,
                )

            ll_out = tmp_dir / f"{idx}_{fx_id}.ll"
            mojo_rc, mojo_err = _run_mojo_oracle(fx_path, ll_out)
            if mojo_rc != expect_mojo:
                return (
                    "fail",
                    None,
                    f"[{fx_id}] mojo exit {mojo_rc} != expected {expect_mojo}\n"
                    f"  stderr: {mojo_err}",
                )

            mc_human = subprocess.run(
                [str(bin_path), str(fx_path)],
                cwd=REPO_ROOT,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            if mc_human.returncode != expect_mc:
                return (
                    "fail",
                    None,
                    f"[{fx_id}] mo-check (human) exit {mc_human.returncode} != expected {expect_mc}\n"
                    f"  stderr: {mc_human.stderr.strip()}",
                )

            mc_json = subprocess.run(
                [str(bin_path), "--output-format", "json", str(fx_path)],
                cwd=REPO_ROOT,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            if mc_json.returncode != expect_mc:
                return (
                    "fail",
                    None,
                    f"[{fx_id}] mo-check (json) exit {mc_json.returncode} != expected {expect_mc}",
                )
            schema_errs = validate_json_schema_v1(mc_json.stdout, expect_mc)
            if schema_errs:
                return (
                    "fail",
                    None,
                    f"[{fx_id}] JSON schema mismatch: {'; '.join(schema_errs)}",
                )

            return (
                "pass",
                f"  PASS     {fx_id} (mojo={mojo_rc}, mo-check={mc_human.returncode})",
                None,
            )

        def _eval_cli_case(item: tuple[int, dict]) -> tuple[str, str | None, str | None]:
            idx, case = item
            case_id = case["id"]
            min_ms = case.get("min_milestone", "M0")
            expect_mojo = case["expect_mojo_exit"]
            expect_mc = case["expect_mo_check_exit"]

            if MILESTONE_ORDER[min_ms] > active_rank:
                mc_smoke = subprocess.run(
                    [str(bin_path), *case["args"]],
                    cwd=REPO_ROOT,
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if mc_smoke.returncode < 0:
                    return (
                        "fail",
                        None,
                        f"[{case_id}] mo-check crashed with signal {-mc_smoke.returncode}",
                    )
                return (
                    "deferred",
                    f"  DEFERRED {case_id} (requires {min_ms}; mo-check smoke={mc_smoke.returncode})",
                    None,
                )

            if case.get("mojo_path") and expect_mojo is not None:
                ll_out = tmp_dir / f"cli_{idx}_{case_id}.ll"
                mojo_rc, _mojo_err = _run_mojo_oracle(
                    REPO_ROOT / case["mojo_path"], ll_out
                )
                if mojo_rc != expect_mojo:
                    return (
                        "fail",
                        None,
                        f"[{case_id}] mojo exit {mojo_rc} != expected {expect_mojo}",
                    )

            mc_proc = subprocess.run(
                [str(bin_path), *case["args"]],
                cwd=REPO_ROOT,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            if mc_proc.returncode != expect_mc:
                return (
                    "fail",
                    None,
                    f"[{case_id}] mo-check exit {mc_proc.returncode} != expected {expect_mc}",
                )
            if expect_mc == 2 and mc_proc.stdout.strip() != "":
                return (
                    "fail",
                    None,
                    f"[{case_id}] expected empty stdout on exit 2, got {mc_proc.stdout!r}",
                )

            return ("pass", f"  PASS     {case_id} (mo-check={mc_proc.returncode})", None)

        fx_items = list(enumerate(manifest["fixtures"]))
        cli_items = list(enumerate(manifest["cli_io"]))
        if jobs == 1:
            fx_results = [_eval_fixture(it) for it in fx_items]
            cli_results = [_eval_cli_case(it) for it in cli_items]
        else:
            with ThreadPoolExecutor(max_workers=jobs) as ex:
                fx_results = list(ex.map(_eval_fixture, fx_items))
                cli_results = list(ex.map(_eval_cli_case, cli_items))

        for status, msg, err in fx_results + cli_results:
            if status == "pass":
                passed += 1
                if not args.quiet and msg:
                    print(msg)
            elif status == "deferred":
                deferred += 1
                if not args.quiet and msg:
                    print(msg)
            else:
                if err:
                    failures.append(err)

    if use_cache and cache_dirty:
        _save_oracle_cache(mojo_ver, oracle_cache)

    if failures:
        print("Differential test suite FAILED:", file=sys.stderr)
        for fail in failures:
            print(f"  - {fail}", file=sys.stderr)
        return 1

    print(
        f"Differential test suite PASSED ({args.milestone}: {passed} active pass, {deferred} deferred)."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
