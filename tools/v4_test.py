#!/usr/bin/env python3
"""Unit test runner for `mo_v4` layers using per-layer `.mojoc` staging."""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import fcntl
import os
import subprocess
import tempfile
import time
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from v4_layer_cache import (
    WARNING_RE,
    compute_env_hash,
    ensure_staged_layers,
    get_mojo_version,
    open_compile_lock,
    resolve_env_dir,
    resolve_mojo_env,
    scan_mo_v4_subpkgs,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run mo_v4 unit tests")
    parser.add_argument("--layers", default="", help="Comma-separated layers")
    parser.add_argument("--filter", default="", help="Substring match on test filenames")
    parser.add_argument("--release", action="store_true", help="Compile tests at -O3")
    parser.add_argument("--force-layers", action="store_true")
    args = parser.parse_args()

    repo_root = TOOLS_DIR.parent
    unit_dir = repo_root / "tests" / "v4" / "unit"
    if not unit_dir.is_dir():
        print(f"No unit test directory: {unit_dir}", file=sys.stderr)
        return 1

    tests = sorted(
        p for p in unit_dir.glob("test_*.mojo") if p.is_file()
    )
    if args.filter:
        tests = [p for p in tests if args.filter in p.name]
    if args.layers:
        req = {x.strip() for x in args.layers.split(",") if x.strip()}
        tests = [
            p for p in tests
            if (scan_mo_v4_subpkgs(p) & req) or any(r in p.name for r in req)
        ]

    if not tests:
        print("No matching v4 unit tests found.")
        return 0

    mojo_bin, env = resolve_mojo_env(repo_root)
    mojo_ver = get_mojo_version(mojo_bin, env, repo_root)
    env_dir = resolve_env_dir(mojo_bin, env)
    env_hash = compute_env_hash(mojo_ver, env_dir)

    needed_layers: set[str] = set()
    for t in tests:
        needed_layers |= scan_mo_v4_subpkgs(t)
    req_list = sorted(needed_layers) if needed_layers else None

    stage_dir, _ = ensure_staged_layers(
        repo_root,
        mojo_bin,
        env,
        mojo_ver,
        env_dir,
        env_hash,
        requested_layers=req_list,
        force=args.force_layers,
        verbose=True,
    )

    opt_level = 3 if args.release else 2
    failed = 0
    with tempfile.TemporaryDirectory(prefix="mo_v4_tests_") as td:
        td_path = Path(td)
        for t in tests:
            out_bin = td_path / t.stem
            t0 = time.monotonic()
            with open_compile_lock() as lock_fh:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
                build_cmd = [
                    mojo_bin,
                    "build",
                    f"-O{opt_level}",
                    "--Werror",
                    "-j",
                    "4",
                    "-I",
                    str(stage_dir),
                    "-I",
                    str(unit_dir),
                    str(t),
                    "-o",
                    str(out_bin),
                ]
                proc = subprocess.run(
                    build_cmd,
                    cwd=repo_root,
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
            if proc.returncode != 0 or WARNING_RE.search(f"{proc.stdout}\n{proc.stderr}"):
                print(f"FAIL BUILD {t.name} ({time.monotonic() - t0:.2f}s)", file=sys.stderr)
                if proc.stdout:
                    sys.stderr.write(proc.stdout)
                if proc.stderr:
                    sys.stderr.write(proc.stderr)
                failed += 1
                continue

            run_proc = subprocess.run(
                [str(out_bin)],
                cwd=repo_root,
                env=env,
                capture_output=True,
                text=True,
                check=False,
                timeout=120,
            )
            dt = time.monotonic() - t0
            if run_proc.returncode != 0:
                print(f"FAIL RUN   {t.name} (rc={run_proc.returncode}, {dt:.2f}s)", file=sys.stderr)
                if run_proc.stdout:
                    sys.stdout.write(run_proc.stdout)
                if run_proc.stderr:
                    sys.stderr.write(run_proc.stderr)
                failed += 1
            else:
                print(f"PASS       {t.name} ({dt:.2f}s)")
                if run_proc.stdout:
                    for line in run_proc.stdout.strip().splitlines():
                        print(f"           {line}")

    print(f"v4 unit tests: {len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
