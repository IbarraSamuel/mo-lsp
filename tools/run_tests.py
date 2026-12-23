#!/usr/bin/env python3
"""Unified test runner for mo-lsp."""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from layer_cache import (
    BIN_CACHE_DIR,
    WARNING_RE,
    compute_env_hash as _compute_env_hash,
    discover_layer_dag,
    ensure_staged_layers,
    evict_bin_cache as _evict_bin_cache,
    open_compile_lock as _open_compile_lock,
    resolve_env_dir as _resolve_env_dir,
    scan_mo_check_subpkgs as _scan_mo_check_subpkgs,
    topo_sort_layers,
)

REPO_ROOT = TOOLS_DIR.parent
ALL_SUITES = ("invariants", "format", "unit", "differential", "integration")
COMPILE_JOBS = "4"
DEFAULT_TEST_JOBS = max(1, min(6, os.cpu_count() or 4))
# Empirically benchmarked (-O1 vs -O2 vs -O3, -j 4, clean MODULAR_CACHE_DIR):
# -O2 beats both -O1 and -O3 on large builds and shares .mojo_cache IR with tools/build.sh --dev (-O2).
UNIT_OPT_LEVEL = 2
SMALL_FILTER_LAZY_THRESHOLD = 3

SUITE_RUNNING_RE = re.compile(r"Running\s+\d+\s+tests\s+for")
SUITE_SUMMARY_RE = re.compile(
    r"Summary\s+\[.*?\]\s+(\d+)\s+tests run:\s+(\d+)\s+passed\s*,\s*(\d+)\s+failed\s*,\s*(\d+)\s+skipped"
)
HARNESS_SUITE_RE = re.compile(
    r"HARNESS_SUITE\s+\S+\s+run=(\d+)\s+passed=(\d+)\s+failed=(\d+)\s+skipped=(\d+)"
)

# Ordered DAG-aligned unit shards (used by --sharded and Wave 2B custom harness).
SHARD_ORDER = ("foundation", "loader_eval", "sema_driver", "lifetimes_tiers")
FOUNDATION_SUBPKGS = frozenset(("ir", "diag", "syntax", "mojoc", "vfs"))
LOADER_EVAL_SUBPKGS = frozenset(("loader", "eval"))
SEMA_SUBPKGS = frozenset(("sema", "index"))
WORKSPACE_SUBPKGS = frozenset(("workspace", "query", "lsp", "driver", "cli"))


def _darwin_rpath_args() -> list[str]:
    if sys.platform == "darwin":
        return [
            "-Xlinker",
            "-rpath",
            "-Xlinker",
            "@executable_path/../.pixi/envs/default/lib",
        ]
    return []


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


def get_mojo_version(mojo_bin: str, env: dict[str, str]) -> str:
    proc = subprocess.run(
        [mojo_bin, "--version"],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.stdout.strip() if proc.returncode == 0 else "unknown"


def compute_src_sha256(src_dir: Path) -> str:
    rel_files: list[tuple[str, Path]] = []
    for root, dirs, files in os.walk(src_dir):
        dirs.sort()
        root_path = Path(root)
        for name in sorted(files):
            if name.endswith(".mojo") or name.endswith(".🔥"):
                p = root_path / name
                rel_files.append((p.relative_to(src_dir).as_posix(), p))
    rel_files.sort(key=lambda item: item[0])

    h = hashlib.sha256()
    for rel_posix, p in rel_files:
        h.update(rel_posix.encode("utf-8"))
        h.update(b"\x00")
        h.update(p.read_bytes())
        h.update(b"\x00")
    return h.hexdigest()


def _transitive_subpkgs_for_units(src_dir: Path, unit_files: list[Path]) -> list[str]:
    dag = discover_layer_dag(src_dir)
    needed: set[str] = set()
    for uf in unit_files:
        needed |= _scan_mo_check_subpkgs(uf)
    if not needed:
        return []
    return topo_sort_layers(dag, needed)


def compute_subpkgs_sha256(src_dir: Path, subpkgs: list[str]) -> str:
    rel_files: list[tuple[str, Path]] = []
    for sp in subpkgs:
        sp_dir = src_dir / "mo_check" / sp
        if not sp_dir.is_dir():
            continue
        for root, dirs, files in os.walk(sp_dir):
            dirs.sort()
            root_path = Path(root)
            for name in sorted(files):
                if name.endswith(".mojo") or name.endswith(".🔥"):
                    p = root_path / name
                    rel_files.append((p.relative_to(src_dir).as_posix(), p))
    rel_files.sort(key=lambda item: item[0])

    h = hashlib.sha256()
    for rel_posix, p in rel_files:
        h.update(rel_posix.encode("utf-8"))
        h.update(b"\x00")
        h.update(p.read_bytes())
        h.update(b"\x00")
    return h.hexdigest()


def assign_unit_shards(unit_files: list[Path]) -> list[tuple[str, list[Path]]]:
    """Partition unit test files into 4 balanced DAG-aligned shards."""
    buckets: dict[str, list[Path]] = {name: [] for name in SHARD_ORDER}
    for uf in unit_files:
        subs = _scan_mo_check_subpkgs(uf)
        stem = uf.stem
        if not subs or subs.issubset(FOUNDATION_SUBPKGS):
            buckets["foundation"].append(uf)
        elif subs.issubset(FOUNDATION_SUBPKGS | LOADER_EVAL_SUBPKGS):
            buckets["loader_eval"].append(uf)
        elif (
            subs.issubset(FOUNDATION_SUBPKGS | LOADER_EVAL_SUBPKGS | SEMA_SUBPKGS)
            or stem.startswith(
                ("test_m4", "test_driver_", "test_cli", "test_m11_workspace")
            )
            or (
                bool(subs & WORKSPACE_SUBPKGS)
                and not stem.startswith(("test_m5", "test_final_", "test_tier5"))
            )
        ):
            buckets["sema_driver"].append(uf)
        else:
            buckets["lifetimes_tiers"].append(uf)
    return [(name, buckets[name]) for name in SHARD_ORDER if buckets[name]]


def run_step(
    cmd: list[str], env: dict[str, str], quiet: bool
) -> tuple[bool, float]:
    t0 = time.monotonic()
    proc = subprocess.run(
        cmd,
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    dt = time.monotonic() - t0
    ok = proc.returncode == 0
    if not ok or not quiet:
        if proc.stdout:
            sys.stdout.write(proc.stdout)
        if proc.stderr:
            sys.stderr.write(proc.stderr)
    return ok, dt


def generate_unified_wrapper_source(unit_files: list[Path]) -> str:
    lines = [
        '"""Auto-generated sharded/unified unit test runner."""',
        "",
        "from std.sys import exit, stderr",
        "from _harness import parse_filter_arg",
    ]
    for idx, uf in enumerate(unit_files):
        lines.append(f"import {uf.stem} as _suite_{idx}")
    lines.append("")
    lines.append("def main() raises:")
    lines.append("    var test_filter = parse_filter_arg()")
    lines.append("    var passed_suites = 0")
    lines.append("    var failed_suites = 0")
    lines.append(f"    var total_suites = {len(unit_files)}")
    for idx, uf in enumerate(unit_files):
        lines.append("    try:")
        lines.append(f"        _suite_{idx}.run_suite(test_filter)")
        lines.append("        passed_suites += 1")
        lines.append("    except e:")
        lines.append("        failed_suites += 1")
        lines.append(f'        print("FAIL suite {uf.name}:", e, file=stderr)')
    lines.append("    if failed_suites > 0:")
    lines.append(
        '        print("Unit runner FAILED:", failed_suites, "of", total_suites, "suites failed.", file=stderr)'
    )
    lines.append("        exit(1)")
    lines.append(
        '    print("Unit runner PASSED: ", passed_suites, "/", total_suites, " suites passed.", sep="")'
    )
    return "\n".join(lines) + "\n"


def _compute_unit_cache_key(
    deps_sha256: str,
    mojo_ver: str,
    env_dir: str,
    unit_files: list[Path],
    wrapper_src: str,
) -> str:
    h = hashlib.sha256()
    h.update(f"deps={deps_sha256}\n".encode("utf-8"))
    h.update(f"mojo={mojo_ver}\n".encode("utf-8"))
    h.update(f"env={env_dir}\n".encode("utf-8"))
    h.update(f"opt=O{UNIT_OPT_LEVEL}\n".encode("utf-8"))
    harness_path = REPO_ROOT / "tests" / "unit" / "_harness.mojo"
    if harness_path.is_file():
        h.update(b"_harness.mojo\x00")
        h.update(harness_path.read_bytes())
        h.update(b"\x00")
    h.update(b"wrapper\x00")
    h.update(wrapper_src.encode("utf-8"))
    h.update(b"\x00")
    for uf in unit_files:
        h.update(uf.name.encode("utf-8"))
        h.update(b"\x00")
        h.update(uf.read_bytes())
        h.update(b"\x00")
    return h.hexdigest()


def _parse_unit_runner_output(stdout: str) -> tuple[int, int, int, int, int]:
    """Parse suite/test totals from either std.testing.TestSuite or custom _harness.mojo output."""
    harness_hits = HARNESS_SUITE_RE.findall(stdout)
    if harness_hits:
        suites_seen = len(harness_hits)
        run_n = sum(int(x[0]) for x in harness_hits)
        pass_n = sum(int(x[1]) for x in harness_hits)
        fail_n = sum(int(x[2]) for x in harness_hits)
        skip_n = sum(int(x[3]) for x in harness_hits)
        return suites_seen, run_n, pass_n, fail_n, skip_n

    suites_seen = len(SUITE_RUNNING_RE.findall(stdout))
    totals = SUITE_SUMMARY_RE.findall(stdout)
    run_n = sum(int(x[0]) for x in totals)
    pass_n = sum(int(x[1]) for x in totals)
    fail_n = sum(int(x[2]) for x in totals)
    skip_n = sum(int(x[3]) for x in totals)
    return suites_seen, run_n, pass_n, fail_n, skip_n


def _build_locked(
    cmd: list[str],
    env: dict[str, str],
    out_bin: Path,
    tmp_bin: Path,
    check_cached: bool,
    evict_cache: bool = True,
) -> tuple[bool, str, str]:
    """Compile into tmp_bin under exclusive compile lock, atomically replacing out_bin."""
    with _open_compile_lock() as lock_fh:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
        if check_cached and out_bin.is_file() and os.access(out_bin, os.X_OK):
            return True, "", ""
        try:
            proc = subprocess.run(
                cmd,
                cwd=REPO_ROOT,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            combined = f"{proc.stdout}\n{proc.stderr}"
            if proc.returncode != 0:
                return False, proc.stdout, proc.stderr
            if WARNING_RE.search(combined):
                return (
                    False,
                    proc.stdout,
                    proc.stderr + "\nerror: compiler/linker warnings detected\n",
                )
            if not tmp_bin.is_file():
                return (
                    False,
                    proc.stdout,
                    proc.stderr + "\nerror: mojo build did not produce output binary\n",
                )
            os.chmod(tmp_bin, 0o755)
            os.replace(tmp_bin, out_bin)
            if evict_cache and out_bin.parent == BIN_CACHE_DIR:
                _evict_bin_cache(BIN_CACHE_DIR, protect={out_bin})
            return True, proc.stdout, proc.stderr
        finally:
            try:
                if tmp_bin.exists():
                    tmp_bin.unlink()
            except OSError:
                pass


def _resolve_unit_include_args(
    mojo_bin: str,
    env: dict[str, str],
    deps_subpkgs: list[str],
    mojo_ver: str,
    env_dir: str,
    env_hash: str,
) -> list[str]:
    """Precompile & stage strictly the needed mo_check layers (zero -I src)."""
    if not deps_subpkgs:
        return []
    stage_dir, _timings = ensure_staged_layers(
        repo_root=REPO_ROOT,
        mojo_bin=mojo_bin,
        env=env,
        mojo_ver=mojo_ver,
        env_dir=env_dir,
        env_hash=env_hash,
        requested_layers=deps_subpkgs,
    )
    return ["-I", str(stage_dir)]


def _compile_unit_bundle(
    mojo_bin: str,
    env: dict[str, str],
    unit_files: list[Path],
    cache_prefix: str,
    no_cache: bool,
    mojo_ver: str,
    env_dir: str,
    env_hash: str,
    full_src_sha256: str,
    total_selected_suites: int,
) -> tuple[Path | None, str, str]:
    """Compile a single unit file or unified/shard wrapper into BIN_CACHE_DIR."""
    src_dir = REPO_ROOT / "src"
    unit_dir = REPO_ROOT / "tests" / "unit"
    deps_subpkgs = _transitive_subpkgs_for_units(src_dir, unit_files)
    deps_sha = (
        compute_subpkgs_sha256(src_dir, deps_subpkgs)
        if deps_subpkgs
        else full_src_sha256
    )

    BIN_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    rpath_args = _darwin_rpath_args()

    if len(unit_files) == 1:
        uf = unit_files[0]
        cache_key = _compute_unit_cache_key(deps_sha, mojo_ver, env_dir, unit_files, "")
        cached_bin = (
            BIN_CACHE_DIR
            / f"{cache_prefix}-{cache_key[:24]}-{env_hash}-O{UNIT_OPT_LEVEL}"
        )
        if not no_cache and cached_bin.is_file() and os.access(cached_bin, os.X_OK):
            try:
                os.utime(cached_bin, None)
            except OSError:
                pass
            return cached_bin, "", ""

        include_args = _resolve_unit_include_args(
            mojo_bin,
            env,
            deps_subpkgs,
            mojo_ver,
            env_dir,
            env_hash,
        )
        tmp_bin = BIN_CACHE_DIR / f".{cached_bin.name}.tmp.{os.getpid()}"
        cmd = [
            mojo_bin,
            "build",
            f"-O{UNIT_OPT_LEVEL}",
            "--Werror",
            "-j",
            COMPILE_JOBS,
            *rpath_args,
            *include_args,
            "-I",
            str(unit_dir),
            str(uf),
            "-o",
            str(tmp_bin),
        ]
        ok_b, out_b, err_b = _build_locked(
            cmd, env, cached_bin, tmp_bin, check_cached=not no_cache
        )
        return (cached_bin if ok_b else None), out_b, err_b

    wrapper_src = generate_unified_wrapper_source(unit_files)
    cache_key = _compute_unit_cache_key(
        deps_sha, mojo_ver, env_dir, unit_files, wrapper_src
    )
    cached_bin = (
        BIN_CACHE_DIR
        / f"{cache_prefix}-{cache_key[:24]}-{env_hash}-O{UNIT_OPT_LEVEL}"
    )
    if not no_cache and cached_bin.is_file() and os.access(cached_bin, os.X_OK):
        try:
            os.utime(cached_bin, None)
        except OSError:
            pass
        return cached_bin, "", ""

    include_args = _resolve_unit_include_args(
        mojo_bin,
        env,
        deps_subpkgs,
        mojo_ver,
        env_dir,
        env_hash,
    )
    with tempfile.TemporaryDirectory(prefix="mo_check_unit_") as tmp_str:
        tmp_dir = Path(tmp_str)
        # Keep fixed basename so Mojo's internal transform cache preserves cross-run reuse.
        wrapper_path = tmp_dir / f"{cache_prefix}.mojo"
        wrapper_path.write_text(wrapper_src, encoding="utf-8")
        tmp_bin = BIN_CACHE_DIR / f".{cached_bin.name}.tmp.{os.getpid()}"
        cmd = [
            mojo_bin,
            "build",
            f"-O{UNIT_OPT_LEVEL}",
            "--Werror",
            "-j",
            COMPILE_JOBS,
            *rpath_args,
            *include_args,
            "-I",
            str(unit_dir),
            str(wrapper_path),
            "-o",
            str(tmp_bin),
        ]
        ok_b, out_b, err_b = _build_locked(
            cmd, env, cached_bin, tmp_bin, check_cached=not no_cache
        )
        return (cached_bin if ok_b else None), out_b, err_b


def _lookup_cached_bundle_bin(
    unit_files: list[Path],
    cache_prefix: str,
    mojo_ver: str,
    env_dir: str,
    env_hash: str,
    full_src_sha256: str,
) -> Path | None:
    """Return already-compiled cached binary path if present on disk, else None."""
    src_dir = REPO_ROOT / "src"
    deps_subpkgs = _transitive_subpkgs_for_units(src_dir, unit_files)
    deps_sha = (
        compute_subpkgs_sha256(src_dir, deps_subpkgs)
        if deps_subpkgs
        else full_src_sha256
    )
    wrapper_src = "" if len(unit_files) == 1 else generate_unified_wrapper_source(unit_files)
    cache_key = _compute_unit_cache_key(
        deps_sha, mojo_ver, env_dir, unit_files, wrapper_src
    )
    cached_bin = (
        BIN_CACHE_DIR
        / f"{cache_prefix}-{cache_key[:24]}-{env_hash}-O{UNIT_OPT_LEVEL}"
    )
    if cached_bin.is_file() and os.access(cached_bin, os.X_OK):
        try:
            os.utime(cached_bin, None)
        except OSError:
            pass
        return cached_bin
    return None


def _run_compiled_unit_bin(
    bin_path: Path,
    env: dict[str, str],
    runtime_filter: str,
) -> subprocess.CompletedProcess[str]:
    cmd = [str(bin_path)]
    if runtime_filter:
        cmd.extend(["--filter", runtime_filter])
    return subprocess.run(
        cmd,
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def run_unit_suites_unified(
    mojo_bin: str,
    env: dict[str, str],
    unit_files: list[Path],
    quiet: bool,
    no_cache: bool,
    test_filter: str = "",
) -> tuple[bool, float]:
    t0 = time.monotonic()
    src_dir = REPO_ROOT / "src"
    full_src_sha256 = compute_src_sha256(src_dir)
    mojo_ver = get_mojo_version(mojo_bin, env)
    env_dir = _resolve_env_dir(mojo_bin, env)
    env_hash = _compute_env_hash(mojo_ver, env_dir)

    prefix = f"unit_single_{unit_files[0].stem}" if len(unit_files) == 1 else "unit_runner"
    cached_bin, out_b, err_b = _compile_unit_bundle(
        mojo_bin=mojo_bin,
        env=env,
        unit_files=unit_files,
        cache_prefix=prefix,
        no_cache=no_cache,
        mojo_ver=mojo_ver,
        env_dir=env_dir,
        env_hash=env_hash,
        full_src_sha256=full_src_sha256,
        total_selected_suites=len(unit_files),
    )
    if cached_bin is None:
        if out_b:
            sys.stdout.write(out_b)
        if err_b:
            sys.stderr.write(err_b)
        return False, time.monotonic() - t0

    # Execute compiled binary AFTER compile lock is released.
    proc = _run_compiled_unit_bin(cached_bin, env, test_filter)
    dt = time.monotonic() - t0
    suites_seen, run_n, pass_n, fail_n, skip_n = _parse_unit_runner_output(proc.stdout)

    if test_filter:
        ok = proc.returncode == 0 and fail_n == 0 and run_n > 0
    else:
        ok = (
            proc.returncode == 0
            and suites_seen == len(unit_files)
            and fail_n == 0
            and skip_n == 0
            and run_n > 0
        )
    if not ok or not quiet:
        if proc.stdout:
            sys.stdout.write(proc.stdout)
        if proc.stderr:
            sys.stderr.write(proc.stderr)
        print(
            f"UNIT_SUITES={suites_seen}/{len(unit_files)} "
            f"run={run_n} passed={pass_n} failed={fail_n} skipped={skip_n}"
        )
    if proc.returncode == 0 and not test_filter and suites_seen != len(unit_files):
        print(
            f"error: expected {len(unit_files)} unit suites to execute, observed {suites_seen}",
            file=sys.stderr,
        )
    return ok, dt


def run_unit_suites_sharded(
    mojo_bin: str,
    env: dict[str, str],
    all_unit_files: list[Path],
    selected_unit_files: list[Path],
    quiet: bool,
    no_cache: bool,
    jobs: int,
    file_filter: str = "",
    test_filter: str = "",
) -> tuple[bool, float]:
    """Build DAG-aligned unit shards (independently cached) and run shard binaries in parallel.

    Fast paths:
    - If `file_filter` is set and every shard covering `selected_unit_files` is ALREADY
      cached on disk (and `file_filter` uniquely identifies those suites), execute the
      cached shard binary with runtime `--filter` (~0.2s, zero recompile).
    - Otherwise, if `len(selected_unit_files) <= SMALL_FILTER_LAZY_THRESHOLD`, compile
      only those filtered files lazily with `-I src` (skipping 35s monolithic precompile).
    """
    t0 = time.monotonic()
    src_dir = REPO_ROOT / "src"
    full_src_sha256 = compute_src_sha256(src_dir)
    mojo_ver = get_mojo_version(mojo_bin, env)
    env_dir = _resolve_env_dir(mojo_bin, env)
    env_hash = _compute_env_hash(mojo_ver, env_dir)

    all_shards = assign_unit_shards(all_unit_files)
    selected_set = set(selected_unit_files)

    # Zero-recompile runtime filter fast path when matching shard(s) are already warm.
    if file_filter and not no_cache and not test_filter:
        covering_shards = [
            (sname, sfiles)
            for sname, sfiles in all_shards
            if any(f in selected_set for f in sfiles)
        ]
        exact_match = all(
            (file_filter in f.stem) == (f in selected_set)
            for _sn, sfiles in covering_shards
            for f in sfiles
        )
        if exact_match and covering_shards:
            cached_bins: list[tuple[str, list[Path], Path]] = []
            all_warm = True
            for sname, sfiles in covering_shards:
                cb = _lookup_cached_bundle_bin(
                    sfiles,
                    f"unit_shard_{sname}",
                    mojo_ver,
                    env_dir,
                    env_hash,
                    full_src_sha256,
                )
                if cb is None:
                    all_warm = False
                    break
                expected_in_shard = [f for f in sfiles if f in selected_set]
                cached_bins.append((sname, expected_in_shard, cb))
            if all_warm and cached_bins:
                workers = max(1, min(jobs, len(cached_bins), 4))
                if workers == 1:
                    exec_results = [
                        (sn, exp, _run_compiled_unit_bin(cb, env, file_filter))
                        for sn, exp, cb in cached_bins
                    ]
                else:
                    with ThreadPoolExecutor(max_workers=workers) as ex:
                        exec_results = list(
                            ex.map(
                                lambda it: (
                                    it[0],
                                    it[1],
                                    _run_compiled_unit_bin(it[2], env, file_filter),
                                ),
                                cached_bins,
                            )
                        )
                dt = time.monotonic() - t0
                all_ok = True
                total_suites = total_run = total_pass = total_fail = total_skip = 0
                for sname, expected_files, proc in exec_results:
                    s_seen, run_n, pass_n, fail_n, skip_n = _parse_unit_runner_output(
                        proc.stdout
                    )
                    shard_ok = (
                        proc.returncode == 0
                        and s_seen == len(expected_files)
                        and fail_n == 0
                        and run_n > 0
                    )
                    if not shard_ok:
                        all_ok = False
                    total_suites += s_seen
                    total_run += run_n
                    total_pass += pass_n
                    total_fail += fail_n
                    total_skip += skip_n
                    if not shard_ok or not quiet:
                        if proc.stdout:
                            sys.stdout.write(proc.stdout)
                        if proc.stderr:
                            sys.stderr.write(proc.stderr)
                if not all_ok or not quiet:
                    print(
                        f"UNIT_SUITES={total_suites}/{len(selected_unit_files)} "
                        f"run={total_run} passed={total_pass} failed={total_fail} "
                        f"skipped={total_skip} (cached runtime filter)"
                    )
                return all_ok, dt

    if len(selected_unit_files) <= SMALL_FILTER_LAZY_THRESHOLD:
        return run_unit_suites_unified(
            mojo_bin, env, selected_unit_files, quiet, no_cache, test_filter=test_filter
        )

    shards = assign_unit_shards(selected_unit_files)
    if len(shards) <= 1:
        return run_unit_suites_unified(
            mojo_bin, env, selected_unit_files, quiet, no_cache, test_filter=test_filter
        )

    built_shards: list[tuple[str, list[Path], Path]] = []
    for shard_name, shard_files in shards:
        cached_bin, out_b, err_b = _compile_unit_bundle(
            mojo_bin=mojo_bin,
            env=env,
            unit_files=shard_files,
            cache_prefix=f"unit_shard_{shard_name}",
            no_cache=no_cache,
            mojo_ver=mojo_ver,
            env_dir=env_dir,
            env_hash=env_hash,
            full_src_sha256=full_src_sha256,
            total_selected_suites=len(selected_unit_files),
        )
        if cached_bin is None:
            if out_b:
                sys.stdout.write(out_b)
            if err_b:
                sys.stderr.write(err_b)
            print(f"error: failed to build unit shard '{shard_name}'", file=sys.stderr)
            return False, time.monotonic() - t0
        built_shards.append((shard_name, shard_files, cached_bin))

    def _run_shard(item: tuple[str, list[Path], Path]):
        shard_name, shard_files, shard_bin = item
        proc = _run_compiled_unit_bin(shard_bin, env, test_filter)
        return shard_name, shard_files, proc

    workers = max(1, min(jobs, len(built_shards), 4))
    if workers == 1:
        exec_results = [_run_shard(it) for it in built_shards]
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            exec_results = list(ex.map(_run_shard, built_shards))

    dt = time.monotonic() - t0
    all_ok = True
    total_suites = 0
    total_run = 0
    total_pass = 0
    total_fail = 0
    total_skip = 0
    for shard_name, shard_files, proc in exec_results:
        s_seen, run_n, pass_n, fail_n, skip_n = _parse_unit_runner_output(proc.stdout)
        if test_filter:
            shard_ok = proc.returncode == 0 and fail_n == 0
        else:
            shard_ok = (
                proc.returncode == 0
                and s_seen == len(shard_files)
                and fail_n == 0
                and skip_n == 0
                and run_n > 0
            )
        if not shard_ok:
            all_ok = False
        total_suites += s_seen
        total_run += run_n
        total_pass += pass_n
        total_fail += fail_n
        total_skip += skip_n
        if not shard_ok or not quiet:
            if proc.stdout:
                sys.stdout.write(proc.stdout)
            if proc.stderr:
                sys.stderr.write(proc.stderr)
            if proc.returncode == 0 and not test_filter and s_seen != len(shard_files):
                print(
                    f"error: shard '{shard_name}' expected {len(shard_files)} suites, observed {s_seen}",
                    file=sys.stderr,
                )

    if test_filter and total_run == 0:
        all_ok = False
        print(
            f"error: --test-filter '{test_filter}' matched 0 tests",
            file=sys.stderr,
        )

    if not all_ok or not quiet:
        print(
            f"UNIT_SUITES={total_suites}/{len(selected_unit_files)} "
            f"run={total_run} passed={total_pass} failed={total_fail} skipped={total_skip} "
            f"(shards={len(built_shards)})"
        )
    return all_ok, dt


def run_unit_suites_per_file(
    mojo_bin: str,
    env: dict[str, str],
    unit_files: list[Path],
    quiet: bool,
    test_filter: str = "",
) -> tuple[bool, float]:
    t0 = time.monotonic()
    src_dir = REPO_ROOT / "src"
    unit_dir = REPO_ROOT / "tests" / "unit"
    mojo_ver = get_mojo_version(mojo_bin, env)
    env_dir = _resolve_env_dir(mojo_bin, env)
    env_hash = _compute_env_hash(mojo_ver, env_dir)
    deps_subpkgs = _transitive_subpkgs_for_units(src_dir, unit_files)
    include_args = _resolve_unit_include_args(
        mojo_bin, env, deps_subpkgs, mojo_ver, env_dir, env_hash
    )
    rpath_args = _darwin_rpath_args()

    unit_ok = True
    with tempfile.TemporaryDirectory(prefix="mo_check_unit_perfile_") as tmp_str:
        tmp_dir = Path(tmp_str)
        for uf in unit_files:
            suite_bin = tmp_dir / uf.stem
            tmp_bin = tmp_dir / f".{uf.stem}.tmp.{os.getpid()}"
            cmd = [
                mojo_bin,
                "build",
                f"-O{UNIT_OPT_LEVEL}",
                "--Werror",
                "-j",
                COMPILE_JOBS,
                *rpath_args,
                *include_args,
                "-I",
                str(unit_dir),
                str(uf),
                "-o",
                str(tmp_bin),
            ]
            ok_b, out_b, err_b = _build_locked(
                cmd, env, suite_bin, tmp_bin, check_cached=False, evict_cache=False
            )
            if not ok_b:
                if out_b:
                    sys.stdout.write(out_b)
                if err_b:
                    sys.stderr.write(err_b)
                unit_ok = False
                continue
            run_cmd = [str(suite_bin)]
            if test_filter:
                run_cmd.extend(["--filter", test_filter])
            ok_r, _ = run_step(run_cmd, env, quiet)
            if not ok_r:
                unit_ok = False
    return unit_ok, time.monotonic() - t0


def main() -> int:
    parser = argparse.ArgumentParser(description="Run mo-lsp verification suites.")
    parser.add_argument(
        "--only",
        default="",
        help="Comma-separated subset of suites: invariants,format,unit,differential,integration",
    )
    parser.add_argument(
        "--dev",
        action="store_true",
        help="Build binary with -O2 (now the default for tests)",
    )
    parser.add_argument(
        "--release",
        action="store_true",
        help="Build bin/mo-check with -O3 instead of default -O2",
    )
    parser.add_argument(
        "--milestone",
        default="M0",
        choices=("M0", "M1", "M2", "M3", "M4", "M5"),
        help="Active milestone for differential tests (default: M0)",
    )
    parser.add_argument(
        "--filter",
        default="",
        help="Substring filter for unit test files (e.g. --filter test_diag_trace)",
    )
    parser.add_argument(
        "--test-filter",
        default="",
        help="Runtime substring filter for individual test_* functions (no recompile if cached)",
    )
    parser.add_argument(
        "--sharded",
        action="store_true",
        help="Compile and run unit tests as 4 DAG-aligned parallel shards (default)",
    )
    parser.add_argument(
        "--unified",
        action="store_true",
        help="Compile all unit tests into one monolithic binary instead of default DAG shards",
    )
    parser.add_argument(
        "--per-file",
        action="store_true",
        help="Compile and run each unit test file individually",
    )
    parser.add_argument(
        "-j",
        "--jobs",
        type=int,
        default=DEFAULT_TEST_JOBS,
        help=f"Parallel worker count for differential/sharded test execution (default: {DEFAULT_TEST_JOBS})",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Bypass cached compiled binaries and format/oracle caches",
    )
    parser.add_argument("-q", "--quiet", action="store_true", help="Hide passing suite output")
    args = parser.parse_args()

    if args.only:
        selected = [s.strip() for s in args.only.split(",") if s.strip()]
        for s in selected:
            if s not in ALL_SUITES:
                print(f"error: unknown suite '{s}'", file=sys.stderr)
                return 2
    else:
        selected = list(ALL_SUITES)

    jobs = max(1, args.jobs)
    mojo_bin, env = resolve_mojo_env()
    results: list[tuple[str, bool, float]] = []

    # Only build bin/mo-check when a suite that invokes the binary is selected (never for --only unit).
    if "differential" in selected or "integration" in selected:
        build_cmd = ["bash", str(REPO_ROOT / "tools" / "build.sh")]
        if args.release:
            build_cmd.append("--release")
        else:
            build_cmd.append("--dev")
        ok, dt = run_step(build_cmd, env, args.quiet)
        results.append(("build", ok, dt))
        if not ok:
            print("Build failed; aborting remaining suites.", file=sys.stderr)
            return 1

    if "invariants" in selected:
        ok_lint, dt_lint = run_step(
            [sys.executable, str(REPO_ROOT / "tests" / "invariants" / "lint_invariants.py")],
            env,
            args.quiet,
        )
        ok_self, dt_self = run_step(
            [
                sys.executable,
                "-B",
                "-m",
                "unittest",
                str(REPO_ROOT / "tests" / "invariants" / "test_harness.py"),
            ],
            env,
            args.quiet,
        )
        results.append(("invariants", ok_lint and ok_self, dt_lint + dt_self))

    if "format" in selected:
        fmt_cmd = [
            sys.executable,
            str(REPO_ROOT / "tests" / "invariants" / "check_format.py"),
        ]
        if args.no_cache:
            fmt_cmd.append("--no-cache")
        ok, dt = run_step(fmt_cmd, env, args.quiet)
        results.append(("format", ok, dt))

    if "unit" in selected:
        all_unit_files = sorted((REPO_ROOT / "tests" / "unit").glob("test_*.mojo"))
        unit_files = all_unit_files
        if args.filter:
            unit_files = [uf for uf in all_unit_files if args.filter in uf.name]
        if not unit_files:
            results.append(("unit", False, 0.0))
            if args.filter:
                print(
                    f"error: no tests/unit/test_*.mojo files matched --filter '{args.filter}'",
                    file=sys.stderr,
                )
            else:
                print("error: no tests/unit/test_*.mojo files found", file=sys.stderr)
        else:
            if args.per_file:
                unit_ok, unit_dt = run_unit_suites_per_file(
                    mojo_bin, env, unit_files, args.quiet, test_filter=args.test_filter
                )
            elif args.unified:
                unit_ok, unit_dt = run_unit_suites_unified(
                    mojo_bin,
                    env,
                    unit_files,
                    args.quiet,
                    args.no_cache,
                    test_filter=args.test_filter,
                )
            else:
                unit_ok, unit_dt = run_unit_suites_sharded(
                    mojo_bin,
                    env,
                    all_unit_files,
                    unit_files,
                    args.quiet,
                    args.no_cache,
                    jobs,
                    file_filter=args.filter,
                    test_filter=args.test_filter,
                )
            results.append(("unit", unit_ok, unit_dt))

    if "differential" in selected:
        diff_cmd = [
            sys.executable,
            str(REPO_ROOT / "tests" / "differential" / "run_differential.py"),
            "--milestone",
            args.milestone,
            "--jobs",
            str(jobs),
        ]
        if args.no_cache:
            diff_cmd.append("--no-oracle-cache")
        if args.quiet:
            diff_cmd.append("-q")
        ok, dt = run_step(diff_cmd, env, args.quiet)
        results.append(("differential", ok, dt))

    if "integration" in selected:
        int_cmd = [
            sys.executable,
            str(REPO_ROOT / "tests" / "integration" / "run_corpus_parse.py"),
        ]
        if args.no_cache:
            int_cmd.append("--no-cache")
        if args.quiet:
            int_cmd.append("-q")
        ok, dt = run_step(int_cmd, env, args.quiet)
        if ok and args.milestone in ("M2", "M3", "M4", "M5"):
            mojoc_cmd = [
                sys.executable,
                str(
                    REPO_ROOT
                    / "tests"
                    / "integration"
                    / "run_mojoc_decode.py"
                ),
            ]
            if args.no_cache:
                mojoc_cmd.append("--no-cache")
            if args.quiet:
                mojoc_cmd.append("-q")
            ok_mojoc, dt_mojoc = run_step(mojoc_cmd, env, args.quiet)
            ok = ok and ok_mojoc
            dt += dt_mojoc
            if ok:
                loader_cmd = [
                    sys.executable,
                    str(
                        REPO_ROOT
                        / "tests"
                        / "integration"
                        / "run_m2_loader_gate.py"
                    ),
                ]
                if args.no_cache:
                    loader_cmd.append("--no-cache")
                if args.quiet:
                    loader_cmd.append("-q")
                ok_loader, dt_loader = run_step(loader_cmd, env, args.quiet)
                ok = ok and ok_loader
                dt += dt_loader
        results.append(("integration", ok, dt))

    print("\n=== Test Summary ===")
    all_ok = True
    for name, ok, dt in results:
        status = "PASS" if ok else "FAIL"
        if not ok:
            all_ok = False
        print(f"  {name:<14} {status:<6} ({dt:.2f}s)")

    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
