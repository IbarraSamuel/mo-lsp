#!/usr/bin/env python3
"""Unit test runner for `mo_v4` layers using per-layer `.mojoc` staging.

Features:
- Content-addressed compiled test binary cache under `$MO_V4_CACHE_DIR/tests`
  (excludes runtime-only env vars such as `MO_V4_DUMP_GOLDEN_OUT` so cache HITs
  still execute with the caller's environment).
- Split compile vs run timing (`[HIT]`/`[MISS] build=X.XXs run=Y.YYs`).
- Size-balanced LPT `--shard K/N` partitioning (staging only layers needed by
  the selected shard).
- Optional runtime concurrency (`-j N`, auto-serializing tests that share fixed
  `/tmp/*.moimg` or `~/.cache/mo-lsp/base_*.moimg` cache files) and compile
  concurrency (`--build-jobs M`, default `1`).
"""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import contextlib
import fcntl
import hashlib
import os
from pathlib import Path
import platform
import queue
import re
import shutil
import subprocess
import threading
import time

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import v4_layer_cache
from v4_layer_cache import (
    COMPILE_LOCK_PATH,
    WARNING_RE,
    compute_env_hash,
    compute_layer_keys,
    discover_layer_dag,
    ensure_perno_mojoc,
    ensure_staged_layers,
    get_mojo_version,
    open_compile_lock,
    resolve_env_dir,
    resolve_mojo_env,
    scan_mo_v4_subpkgs,
    topo_sort_layers,
)

TEST_CACHE_SCHEMA_VERSION = "v1"
TEST_CACHE_KEEP_PER_STEM = 2
TEST_RUN_TIMEOUT_S = 120

SHARD_RE = re.compile(r"^(\d+)/(\d+)$", re.ASCII)
TARGET_CPU_RE = re.compile(r"^[A-Za-z0-9._-]+$", re.ASCII)
LOCAL_IMPORT_RE = re.compile(
    r"^\s*(?:from|import)\s+([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*)"
)

# Tests that read/write shared fixed-path `.moimg` caches on disk:
# - `test_sig.mojo` writes `/tmp/mo_v4_test_sig_std.moimg` unconditionally.
# - `test_sema_traits.mojo` reads `/tmp/mo_v4_test_resolve_std.moimg` or
#   `/tmp/mo_v4_test_sig_std.moimg`, falling back to
#   `/tmp/mo_v4_test_sema_traits_std.moimg`.
# - `test_resolve.mojo` reads/writes `/tmp/mo_v4_test_resolve_std.moimg`.
# - `test_instantiate.mojo` reads/writes `/tmp/mo_v4_test_interp_std.moimg`.
# - `test_sema_expr.mojo` reads/writes `/tmp/mo_v4_test_sema_expr_std_v5.moimg`.
# - `test_lsp_l1.mojo` / `test_lsp_l2.mojo` read/write `default_cache_dir()/base_*.moimg`.
# Writes use `atomic_write_file` (PID temp + fsync + rename), and we serialize
# this group when `-j > 1` so concurrent runs stay strictly race-free.
SHARED_MOIMG_GROUP = frozenset(
    {
        "test_sig.mojo",
        "test_sema_traits.mojo",
        "test_resolve.mojo",
        "test_instantiate.mojo",
        "test_sema_expr.mojo",
        "test_lsp_l1.mojo",
        "test_lsp_l2.mojo",
    }
)

# Empirical cold `-O2 --Werror` (build_s + run_s) weights in integer seconds,
# measured on a 4-vCPU / 15-GiB Linux VM (Mojo 1.3.0).
# Tests marked `[-j 4]` ran with `--build-jobs 1`; others ran with `--build-jobs 2`
# (inner `-j 2`), which increases per-test CPU time ~15-25% while cutting wall time ~1.57x.
HEAVY_WEIGHT_OVERRIDES: dict[str, int] = {
    "test_base.mojo": 23,  # [-j 4] 23.30s + 0.03s
    "test_base_image.mojo": 27,  # [-j 2] 26.84s + 0.34s
    "test_cli_v4.mojo": 299,  # [-j 2] 297.22s + 1.60s
    "test_closures_d3.mojo": 300,  # [-j 4] 299.34s + 0.16s
    "test_core_ir.mojo": 14,  # [-j 2] 13.69s + 0.01s
    "test_cst.mojo": 23,  # [-j 2] 23.09s + 0.04s
    "test_d5_comptime_imports.mojo": 373,  # [-j 2] 372.65s + 0.19s
    "test_d6a.mojo": 380,  # [-j 2] 379.64s + 0.09s
    "test_d6b.mojo": 381,  # [-j 2] 380.74s + 0.14s
    "test_decorators_d2.mojo": 377,  # [-j 2] 376.99s + 0.33s
    "test_deferral_d4c.mojo": 383,  # [-j 2] 383.34s + 0.10s
    "test_indices.mojo": 41,  # [-j 2] 40.59s + 0.09s
    "test_instantiate.mojo": 90,  # [-j 2] 88.87s + 1.29s
    "test_interp_builtins.mojo": 20,  # [-j 2] 20.12s + 0.01s
    "test_interp_core.mojo": 37,  # [-j 2] 36.69s + 0.02s
    "test_item_tree.mojo": 15,  # [-j 2] 15.40s + 0.01s
    "test_life_c2.mojo": 378,  # [-j 2] 378.21s + 0.24s
    "test_life_c3.mojo": 379,  # [-j 2] 379.07s + 0.19s
    "test_life_c4.mojo": 372,  # [-j 2] 372.26s + 0.19s
    "test_life_cfg.mojo": 15,  # [-j 4] 15.38s + 0.02s
    "test_life_check.mojo": 38,  # [-j 2] 37.88s + 0.02s
    "test_life_init.mojo": 44,  # [-j 2] 44.30s + 0.02s
    "test_life_v3_scenarios.mojo": 38,  # [-j 2] 38.08s + 0.02s
    "test_lint_d1.mojo": 404,  # [-j 2] 404.20s + 0.10s
    "test_lsp_l1.mojo": 366,  # [-j 4] 365.79s + 0.04s (post-opt)
    "test_lsp_l2.mojo": 372,  # [-j 4] 371.89s + 0.24s
    "test_lsp_proto.mojo": 37,  # [-j 2] 37.03s + 0.05s
    "test_mojoc_lower.mojo": 55,  # [-j 2] 53.60s + 1.27s
    "test_query_db.mojo": 23,  # [-j 4] 22.95s + 0.07s
    "test_resolve.mojo": 84,  # [-j 2] 82.69s + 1.45s
    "test_sema_expr.mojo": 273,  # [-j 2] 271.50s + 1.93s
    "test_sema_infer.mojo": 28,  # [-j 2] 27.88s + 0.02s
    "test_sema_overload.mojo": 30,  # [-j 2] 29.95s + 0.02s
    "test_sema_traits.mojo": 94,  # [-j 2] 93.67s + 0.06s
    "test_sig.mojo": 91,  # [-j 2] 89.74s + 1.35s
    "test_td_codegen.mojo": 8,  # [-j 2] 8.10s + 0.02s
    "test_traits_d4b.mojo": 369,  # [-j 2] 369.04s + 0.08s
    "test_vfs.mojo": 27,  # [-j 2] 27.45s + 0.04s
    "test_where_constraints_d4a.mojo": 379,  # [-j 2] 378.58s + 0.12s
}

_LSP_SERVER_IMPORT_RE = re.compile(
    r"^\s*(?:from\s+mo_v4\.lsp(?:\.server)?\s+import|import\s+mo_v4\.lsp(?:\.server)?\b)",
    re.MULTILINE,
)
_ENGINE_DRIVER_IMPORT_RE = re.compile(
    r"^\s*(?:from\s+mo_v4\.engine(?:\.driver)?\s+import|import\s+mo_v4\.engine(?:\.driver)?\b)",
    re.MULTILINE,
)


def get_cache_dir() -> Path:
    raw = (os.environ.get("MO_V4_CACHE_DIR") or "").strip()
    return Path(raw) if raw else v4_layer_cache.CACHE_DIR


def resolve_target_cpu() -> str:
    raw = (os.environ.get("MO_V4_TARGET_CPU") or "").strip()
    if not raw:
        return ""
    if not TARGET_CPU_RE.fullmatch(raw) or raw.startswith("-"):
        raise ValueError(
            f"invalid MO_V4_TARGET_CPU '{raw}': expected ^[A-Za-z0-9._-]+$ without leading '-'"
        )
    return raw


def parse_shard_spec(spec: str) -> tuple[int, int]:
    m = SHARD_RE.fullmatch(spec.strip())
    if not m:
        raise ValueError(f"invalid --shard '{spec}': expected K/N (e.g. 1/4)")
    k = int(m.group(1))
    n = int(m.group(2))
    if n < 1 or k < 1 or k > n:
        raise ValueError(
            f"invalid --shard '{spec}': require 1 <= K <= N with positive integers"
        )
    return k, n


def estimate_test_weight(
    test_path: Path,
    dag: dict[str, list[str]] | None = None,
    weight_overrides: dict[str, int] | None = None,
) -> int:
    """Estimate cold compile+run seconds using empirical overrides + dependency fallback."""
    overrides = HEAVY_WEIGHT_OVERRIDES if weight_overrides is None else weight_overrides
    if test_path.name in overrides:
        return overrides[test_path.name]

    size = test_path.stat().st_size
    try:
        text = test_path.read_text(encoding="utf-8")
    except OSError:
        return max(10, size // 1500)

    if _LSP_SERVER_IMPORT_RE.search(text) or _ENGINE_DRIVER_IMPORT_RE.search(text):
        return 370
    if dag is not None:
        trans = set(topo_sort_layers(dag, scan_mo_v4_subpkgs(test_path)))
        if "sema_expr" in trans:
            return max(35, size // 700)
        if "sig" in trans and "resolve" in trans:
            return 85
    return max(10, size // 1500)


def partition_lpt(
    tests: list[Path],
    n_shards: int,
    weight_overrides: dict[str, int] | None = None,
    dag: dict[str, list[str]] | None = None,
) -> list[list[Path]]:
    """Assign tests to `n_shards` using Longest Processing Time (LPT)."""
    weighted = [
        (estimate_test_weight(p, dag=dag, weight_overrides=weight_overrides), p.name, p)
        for p in tests
    ]
    weighted.sort(key=lambda item: (-item[0], item[1]))

    loads = [0] * n_shards
    buckets: list[list[Path]] = [[] for _ in range(n_shards)]
    for w, _, p in weighted:
        target = min(range(n_shards), key=lambda idx: (loads[idx], idx))
        buckets[target].append(p)
        loads[target] += w

    return [sorted(b, key=lambda p: p.name) for b in buckets]


def _resolve_local_module_path(unit_dir: Path, mod_name: str) -> Path | None:
    parts = mod_name.split(".")
    if not parts or parts[0] in ("std", "mo_v4", "perno", "mojn", "motoml"):
        return None
    base = unit_dir.joinpath(*parts)
    candidates = (
        base.with_suffix(".mojo"),
        base.with_suffix(".🔥"),
        base / "__init__.mojo",
        base / "__init__.🔥",
    )
    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    return None


def collect_local_helpers(test_path: Path, unit_dir: Path) -> tuple[list[Path], set[str]]:
    """Return sorted local helper files transitively imported from `unit_dir` and their `mo_v4` subpkgs."""
    root_resolved = test_path.resolve()
    visited: set[Path] = {root_resolved}
    helpers: list[Path] = []
    helper_layers: set[str] = set()
    stack: list[Path] = [root_resolved]

    while stack:
        cur = stack.pop()
        try:
            text = cur.read_text(encoding="utf-8")
        except OSError:
            continue
        for line in text.splitlines():
            m = LOCAL_IMPORT_RE.match(line)
            if not m:
                continue
            cand = _resolve_local_module_path(unit_dir, m.group(1))
            if cand is None or cand in visited:
                continue
            visited.add(cand)
            helpers.append(cand)
            helper_layers |= scan_mo_v4_subpkgs(cand)
            stack.append(cand)

    helpers.sort(key=lambda p: p.relative_to(unit_dir.resolve()).as_posix())
    return helpers, helper_layers


def compute_test_cache_key(
    test_path: Path,
    unit_dir: Path,
    helpers: list[Path],
    test_layer_order: list[str],
    all_layer_keys: dict[str, str],
    perno_name: str,
    opt_level: int,
    compiler_flags: tuple[str, ...],
    mojo_ver: str,
    env_dir: str,
    target_cpu: str = "",
    extra_mojoc_fp: str | None = None,
) -> str:
    """Compute a content-addressed SHA-256 key independent of runtime env vars and shard layout."""
    unit_resolved = unit_dir.resolve()
    target_arch = f"{sys.platform}:{platform.machine()}"
    h = hashlib.sha256()
    h.update(f"schema={TEST_CACHE_SCHEMA_VERSION}\n".encode("utf-8"))
    if extra_mojoc_fp is None:
        extra_mojoc_fp = v4_layer_cache.compute_extra_mojoc_fingerprint(env_dir)
    h.update(
        f"mojo={mojo_ver}\nenv={env_dir}\nextra_mojoc={extra_mojoc_fp}\narch={target_arch}\ncpu={target_cpu}\n".encode(
            "utf-8"
        )
    )
    h.update(f"opt=-O{opt_level}\nflags={','.join(compiler_flags)}\n".encode("utf-8"))
    h.update(f"perno={perno_name}\n".encode("utf-8"))
    for layer in sorted(test_layer_order):
        h.update(f"layer:{layer}={all_layer_keys[layer]}\n".encode("utf-8"))

    h.update(f"test={test_path.name}\n".encode("utf-8"))
    h.update(test_path.read_bytes())
    h.update(b"\x00")
    for hp in helpers:
        rel = hp.relative_to(unit_resolved).as_posix()
        h.update(f"helper={rel}\n".encode("utf-8"))
        h.update(hp.read_bytes())
        h.update(b"\x00")
    return h.hexdigest()


def _is_valid_cached_binary(bin_path: Path) -> bool:
    try:
        st = bin_path.stat()
        return bin_path.is_file() and st.st_size > 0 and os.access(bin_path, os.X_OK)
    except OSError:
        return False


def _prune_test_cache(
    test_cache_dir: Path,
    stem: str,
    keep_path: Path,
    keep_count: int = TEST_CACHE_KEEP_PER_STEM,
) -> None:
    pat = re.compile(rf"^{re.escape(stem)}-[0-9a-f]{{24}}$")
    entries: list[tuple[float, Path]] = []
    try:
        for entry in test_cache_dir.iterdir():
            if not pat.fullmatch(entry.name):
                continue
            try:
                st = entry.stat()
                if entry.is_file():
                    entries.append((st.st_mtime, entry))
            except OSError:
                continue
    except OSError:
        return

    entries.sort(key=lambda item: item[0], reverse=True)
    other_limit = max(0, keep_count - 1)
    kept_others = 0
    for _, entry in entries:
        if entry.name == keep_path.name:
            continue
        if kept_others < other_limit:
            kept_others += 1
            continue
        try:
            entry.unlink(missing_ok=True)
        except OSError:
            pass


def _open_slot_lock(slot: int):
    lock_path = Path(f"{COMPILE_LOCK_PATH}.slot{slot}")
    lock_fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o666)
    return os.fdopen(lock_fd, "r+", encoding="utf-8")


def _compile_test_binary(
    test_path: Path,
    bin_path: Path,
    test_cache_dir: Path,
    repo_root: Path,
    unit_dir: Path,
    stage_dir: Path,
    mojo_bin: str,
    env: dict[str, str],
    opt_level: int,
    compiler_flags: tuple[str, ...],
    inner_j: int,
    build_jobs: int,
    slot_queue: queue.Queue[int] | None,
    prune_lock: threading.Lock,
) -> tuple[bool, bool, float, str]:
    """Ensure `bin_path` exists and is clean-built.

    Returns `(ok, cache_hit, build_s, err_text)`.
    """
    if _is_valid_cached_binary(bin_path):
        try:
            os.utime(bin_path, None)
        except OSError:
            pass
        with prune_lock:
            _prune_test_cache(test_cache_dir, test_path.stem, bin_path)
        return True, True, 0.0, ""

    test_cache_dir.mkdir(parents=True, exist_ok=True)
    slot = slot_queue.get() if slot_queue is not None else None
    tmp_bin = test_cache_dir / f".{bin_path.name}.tmp.{os.getpid()}.{threading.get_ident()}"
    try:
        with contextlib.ExitStack() as lock_stack:
            compile_fh = lock_stack.enter_context(open_compile_lock())
            if build_jobs == 1:
                fcntl.flock(compile_fh.fileno(), fcntl.LOCK_EX)
            else:
                fcntl.flock(compile_fh.fileno(), fcntl.LOCK_SH)
                slot_fh = lock_stack.enter_context(_open_slot_lock(slot or 0))
                fcntl.flock(slot_fh.fileno(), fcntl.LOCK_EX)
            if _is_valid_cached_binary(bin_path):
                try:
                    os.utime(bin_path, None)
                except OSError:
                    pass
                with prune_lock:
                    _prune_test_cache(test_cache_dir, test_path.stem, bin_path)
                return True, True, 0.0, ""

            build_cmd = [
                mojo_bin,
                "build",
                *compiler_flags,
                "-j",
                str(inner_j),
                "-I",
                str(stage_dir),
                "-I",
                str(unit_dir),
                str(test_path),
                "-o",
                str(tmp_bin),
            ]
            t0 = time.monotonic()
            proc = subprocess.run(
                build_cmd,
                cwd=repo_root,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            build_s = time.monotonic() - t0
            combined = f"{proc.stdout}\n{proc.stderr}"
            if (
                proc.returncode != 0
                or WARNING_RE.search(combined)
                or not tmp_bin.is_file()
                or tmp_bin.stat().st_size == 0
            ):
                err_text = ""
                if proc.stdout:
                    err_text += proc.stdout
                if proc.stderr:
                    err_text += proc.stderr
                return False, False, build_s, err_text

            try:
                mode = tmp_bin.stat().st_mode
                os.chmod(tmp_bin, mode | 0o111)
            except OSError:
                pass
            if bin_path.is_dir() and not bin_path.is_symlink():
                shutil.rmtree(bin_path)
            os.replace(tmp_bin, bin_path)
            with prune_lock:
                _prune_test_cache(test_cache_dir, test_path.stem, bin_path)
            return True, False, build_s, ""
    finally:
        try:
            tmp_bin.unlink(missing_ok=True)
        except OSError:
            pass
        if slot_queue is not None and slot is not None:
            slot_queue.put(slot)


def _run_one_test(
    test_path: Path,
    bin_path: Path,
    test_cache_dir: Path,
    repo_root: Path,
    unit_dir: Path,
    stage_dir: Path,
    mojo_bin: str,
    env: dict[str, str],
    opt_level: int,
    compiler_flags: tuple[str, ...],
    inner_j: int,
    build_jobs: int,
    slot_queue: queue.Queue[int] | None,
    prune_lock: threading.Lock,
    shared_moimg_lock: threading.Lock,
    run_sem: threading.Semaphore,
    use_shared_moimg_lock: bool,
) -> dict[str, object]:
    # Compile/lookup and execute; rebuild once if a cached binary triggers OSError (e.g. ENOEXEC).
    for attempt in range(2):
        ok, hit, build_s, build_err = _compile_test_binary(
            test_path,
            bin_path,
            test_cache_dir,
            repo_root,
            unit_dir,
            stage_dir,
            mojo_bin,
            env,
            opt_level,
            compiler_flags,
            inner_j,
            build_jobs,
            slot_queue,
            prune_lock,
        )
        cache_hit = hit if attempt == 0 else False
        if not ok:
            return {
                "name": test_path.name,
                "status": "FAIL_BUILD",
                "hit": False,
                "build_s": build_s,
                "run_s": 0.0,
                "rc": 1,
                "stdout": "",
                "stderr": build_err,
            }

        with run_sem:
            lock_obj = shared_moimg_lock if use_shared_moimg_lock else None
            if lock_obj is not None:
                lock_obj.acquire()
            try:
                t_run = time.monotonic()
                try:
                    run_proc = subprocess.run(
                        [str(bin_path)],
                        cwd=repo_root,
                        env=env,
                        capture_output=True,
                        text=True,
                        check=False,
                        timeout=TEST_RUN_TIMEOUT_S,
                    )
                except subprocess.TimeoutExpired as exc:
                    run_s = time.monotonic() - t_run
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
                    return {
                        "name": test_path.name,
                        "status": "FAIL_TIMEOUT",
                        "hit": cache_hit,
                        "build_s": build_s,
                        "run_s": run_s,
                        "rc": -9,
                        "stdout": out,
                        "stderr": err,
                    }
                except OSError as exc:
                    run_s = time.monotonic() - t_run
                    if cache_hit and attempt == 0:
                        try:
                            bin_path.unlink(missing_ok=True)
                        except OSError:
                            pass
                        continue  # rebuild once and retry
                    return {
                        "name": test_path.name,
                        "status": "FAIL_RUN",
                        "hit": cache_hit,
                        "build_s": build_s,
                        "run_s": run_s,
                        "rc": 126,
                        "stdout": "",
                        "stderr": f"failed to execute {bin_path}: {exc}\n",
                    }
                run_s = time.monotonic() - t_run
            finally:
                if lock_obj is not None:
                    lock_obj.release()

        return {
            "name": test_path.name,
            "status": "PASS" if run_proc.returncode == 0 else "FAIL_RUN",
            "hit": cache_hit,
            "build_s": build_s,
            "run_s": run_s,
            "rc": run_proc.returncode,
            "stdout": run_proc.stdout or "",
            "stderr": run_proc.stderr or "",
        }

    raise AssertionError("unreachable")


def _emit_result(res: dict[str, object], print_lock: threading.Lock) -> None:
    status = str(res["status"])
    name = str(res["name"])
    tag = "HIT" if res["hit"] else "MISS"
    build_s = float(res["build_s"])  # type: ignore[arg-type]
    run_s = float(res["run_s"])  # type: ignore[arg-type]
    rc = int(res["rc"])  # type: ignore[arg-type]
    stdout = str(res["stdout"])
    stderr = str(res["stderr"])

    with print_lock:
        if status == "FAIL_BUILD":
            print(
                f"FAIL BUILD [MISS] {name} (build={build_s:.2f}s)",
                file=sys.stderr,
                flush=True,
            )
            if stderr:
                sys.stderr.write(stderr)
                sys.stderr.flush()
        elif status == "FAIL_TIMEOUT":
            print(
                f"FAIL RUN   [{tag:4s}] {name} (timeout={TEST_RUN_TIMEOUT_S}s, build={build_s:.2f}s run={run_s:.2f}s)",
                file=sys.stderr,
                flush=True,
            )
            if stdout:
                sys.stdout.write(stdout)
                sys.stdout.flush()
            if stderr:
                sys.stderr.write(stderr)
                sys.stderr.flush()
        elif status == "FAIL_RUN":
            print(
                f"FAIL RUN   [{tag:4s}] {name} (rc={rc}, build={build_s:.2f}s run={run_s:.2f}s)",
                file=sys.stderr,
                flush=True,
            )
            if stdout:
                sys.stdout.write(stdout)
                sys.stdout.flush()
            if stderr:
                sys.stderr.write(stderr)
                sys.stderr.flush()
        else:
            print(
                f"PASS       [{tag:4s}] {name} (build={build_s:.2f}s run={run_s:.2f}s)",
                flush=True,
            )
            if stdout:
                for line in stdout.strip().splitlines():
                    print(f"           {line}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run mo_v4 unit tests")
    parser.add_argument("--layers", default="", help="Comma-separated layers")
    parser.add_argument("--filter", default="", help="Substring match on test filenames")
    parser.add_argument("--release", action="store_true", help="Compile tests at -O3")
    parser.add_argument("--force-layers", action="store_true")
    parser.add_argument(
        "--shard",
        default="",
        help="Run size-balanced LPT shard K/N (1-indexed, e.g. 1/4)",
    )
    parser.add_argument(
        "-j",
        "--jobs",
        type=int,
        default=1,
        help="Max concurrent test binary executions (default: 1)",
    )
    parser.add_argument(
        "--build-jobs",
        type=int,
        default=1,
        help="Max concurrent mojo build compilations (default: 1)",
    )
    args = parser.parse_args()

    if args.jobs < 1:
        print(f"invalid -j/--jobs '{args.jobs}': must be >= 1", file=sys.stderr)
        return 2
    if args.build_jobs < 1:
        print(
            f"invalid --build-jobs '{args.build_jobs}': must be >= 1",
            file=sys.stderr,
        )
        return 2

    shard_spec: tuple[int, int] | None = None
    if args.shard:
        try:
            shard_spec = parse_shard_spec(args.shard)
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            return 2

    try:
        target_cpu = resolve_target_cpu()
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    repo_root = TOOLS_DIR.parent
    unit_dir = repo_root / "tests" / "v4" / "unit"
    if not unit_dir.is_dir():
        print(f"No unit test directory: {unit_dir}", file=sys.stderr)
        return 1

    all_tests = sorted(p for p in unit_dir.glob("test_*.mojo") if p.is_file())
    tests = all_tests
    if args.filter:
        tokens = [tok.strip() for tok in args.filter.split(",") if tok.strip()]
        tests = [p for p in tests if any(tok in p.name for tok in tokens)]
    if args.layers:
        req = {x.strip() for x in args.layers.split(",") if x.strip()}
        tests = [
            p
            for p in tests
            if (scan_mo_v4_subpkgs(p) & req) or any(r in p.name for r in req)
        ]

    src_dir = repo_root / "src"
    dag = discover_layer_dag(src_dir)

    if shard_spec is not None and tests:
        shard_k, shard_n = shard_spec
        buckets = partition_lpt(tests, shard_n, dag=dag)
        total_matched = len(tests)
        tests = buckets[shard_k - 1]
        shard_bytes = sum(p.stat().st_size for p in tests)
        shard_est_s = sum(estimate_test_weight(p, dag=dag) for p in tests)
        print(
            f"Shard {shard_k}/{shard_n}: {len(tests)}/{total_matched} tests "
            f"({shard_bytes:,} bytes, est_cold={shard_est_s}s)",
            flush=True,
        )

    if not tests:
        print("No matching v4 unit tests found.")
        return 0

    t_wall0 = time.monotonic()
    mojo_bin, env = resolve_mojo_env(repo_root)
    mojo_ver = get_mojo_version(mojo_bin, env, repo_root)
    env_dir = resolve_env_dir(mojo_bin, env)
    env_hash = compute_env_hash(mojo_ver, env_dir)
    cache_dir = get_cache_dir()
    test_cache_dir = cache_dir / "tests"

    helpers_map: dict[Path, list[Path]] = {}
    direct_layers_map: dict[Path, set[str]] = {}
    needed_layers: set[str] = set()
    for t in tests:
        helpers, helper_layers = collect_local_helpers(t, unit_dir)
        d_layers = scan_mo_v4_subpkgs(t) | helper_layers
        helpers_map[t] = helpers
        direct_layers_map[t] = d_layers
        needed_layers |= d_layers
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
        cache_dir=cache_dir,
    )

    perno_mojoc = ensure_perno_mojoc(
        repo_root,
        mojo_bin,
        env,
        mojo_ver,
        env_dir,
        env_hash,
        force=False,
        verbose=False,
        cache_dir=cache_dir,
    )
    all_order = topo_sort_layers(dag, req_list)
    all_layer_keys = compute_layer_keys(
        src_dir, dag, all_order, mojo_ver, env_dir, perno_mojoc.name
    )

    opt_level = 3 if args.release else 2
    compiler_flags = (
        (f"-O{opt_level}", "--Werror", "--target-cpu", target_cpu)
        if target_cpu
        else (f"-O{opt_level}", "--Werror")
    )
    cpu_count = os.cpu_count() or 4
    inner_j = (
        min(4, cpu_count)
        if args.build_jobs == 1
        else max(1, cpu_count // args.build_jobs)
    )

    extra_mojoc_fp = v4_layer_cache.compute_extra_mojoc_fingerprint(env_dir)
    plan: list[tuple[Path, Path]] = []
    for t in tests:
        t_order = topo_sort_layers(dag, direct_layers_map[t])
        key = compute_test_cache_key(
            t,
            unit_dir,
            helpers_map[t],
            t_order,
            all_layer_keys,
            perno_mojoc.name,
            opt_level,
            compiler_flags,
            mojo_ver,
            env_dir,
            target_cpu=target_cpu,
            extra_mojoc_fp=extra_mojoc_fp,
        )
        plan.append((t, test_cache_dir / f"{t.stem}-{key[:24]}"))

    slot_queue: queue.Queue[int] | None = None
    if args.build_jobs > 1:
        slot_queue = queue.Queue()
        for slot in range(args.build_jobs):
            slot_queue.put(slot)

    prune_lock = threading.Lock()
    print_lock = threading.Lock()
    shared_moimg_lock = threading.Lock()
    run_sem = threading.Semaphore(args.jobs)
    max_workers = max(args.jobs, args.build_jobs)

    results: list[dict[str, object]] = []
    if max_workers == 1:
        for t, bin_path in plan:
            res = _run_one_test(
                t,
                bin_path,
                test_cache_dir,
                repo_root,
                unit_dir,
                stage_dir,
                mojo_bin,
                env,
                opt_level,
                compiler_flags,
                inner_j,
                args.build_jobs,
                slot_queue,
                prune_lock,
                shared_moimg_lock,
                run_sem,
                use_shared_moimg_lock=False,
            )
            _emit_result(res, print_lock)
            results.append(res)
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [
                pool.submit(
                    _run_one_test,
                    t,
                    bin_path,
                    test_cache_dir,
                    repo_root,
                    unit_dir,
                    stage_dir,
                    mojo_bin,
                    env,
                    opt_level,
                    compiler_flags,
                    inner_j,
                    args.build_jobs,
                    slot_queue,
                    prune_lock,
                    shared_moimg_lock,
                    run_sem,
                    use_shared_moimg_lock=(args.jobs > 1 and t.name in SHARED_MOIMG_GROUP),
                )
                for t, bin_path in plan
            ]
            for fut in as_completed(futs):
                res = fut.result()
                _emit_result(res, print_lock)
                results.append(res)

    wall_s = time.monotonic() - t_wall0
    failed = sum(1 for r in results if r["status"] != "PASS")
    hits = sum(1 for r in results if r["hit"])
    misses = len(results) - hits
    sum_build = sum(float(r["build_s"]) for r in results)  # type: ignore[arg-type]
    sum_run = sum(float(r["run_s"]) for r in results)  # type: ignore[arg-type]
    print(
        f"v4 unit tests: {len(results) - failed}/{len(results)} passed "
        f"({hits} HIT, {misses} MISS, build={sum_build:.2f}s, run={sum_run:.2f}s, wall={wall_s:.2f}s)",
        flush=True,
    )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
