#!/usr/bin/env python3
"""Read-only external corpus parse validation (800+ .mojo files across 4 repos)."""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import fcntl
import hashlib
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from layer_cache import (
    BIN_CACHE_DIR,
    WARNING_RE,
    compute_env_hash,
    ensure_staged_layers,
    evict_bin_cache as _evict_bin_cache,
    open_compile_lock as _open_compile_lock,
    resolve_env_dir,
)

PARSE_CORPUS_SRC = REPO_ROOT / "tests" / "integration" / "parse_corpus.mojo"
COMPILE_JOBS = "4"
CORPUS_OPT_LEVEL = 2
TRANSITIVE_SUBPKGS = ("ir", "diag", "syntax")

CORPUS_ROOTS: tuple[tuple[str, Path, int], ...] = (
    ("modular/Mojo/stdlib", Path("/Users/samuel/coding/mojo/modular/Mojo/stdlib"), 720),
    ("motoml/src", Path("/Users/samuel/coding/mojo/motoml/src"), 25),
    ("mostra/src", Path("/Users/samuel/coding/mojo/mostra/src"), 23),
    ("mnist_mojo/src", Path("/Users/samuel/coding/mojo/mnist_mojo/src"), 10),
)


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


def _compute_files_sha256(src_dir: Path, subpkgs: tuple[str, ...] | None = None) -> str:
    rel_files: list[tuple[str, Path]] = []
    roots: list[Path]
    if subpkgs is None:
        roots = [src_dir]
    else:
        roots = []
        for sp in subpkgs:
            sp_dir = src_dir / "mo_check" / sp
            if sp_dir.is_dir():
                roots.append(sp_dir)

    for base in roots:
        for root, dirs, files in os.walk(base):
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


def _ensure_cached_runner(
    mojo_bin: str, env: dict[str, str], no_cache: bool, quiet: bool
) -> Path:
    src_dir = REPO_ROOT / "src"
    ver_proc = subprocess.run(
        [mojo_bin, "--version"],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    mojo_ver = ver_proc.stdout.strip() if ver_proc.returncode == 0 else "unknown"
    env_dir = resolve_env_dir(mojo_bin, env)
    env_hash = compute_env_hash(mojo_ver, env_dir)
    deps_sha = _compute_files_sha256(src_dir, TRANSITIVE_SUBPKGS)
    h = hashlib.sha256()
    h.update(f"deps={deps_sha}\nmojo={mojo_ver}\nenv={env_dir}\nopt=O{CORPUS_OPT_LEVEL}\n".encode("utf-8"))
    h.update(PARSE_CORPUS_SRC.read_bytes())
    cache_key = h.hexdigest()[:24]

    BIN_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_bin = (
        BIN_CACHE_DIR
        / f"parse_corpus-{cache_key}-{env_hash}-O{CORPUS_OPT_LEVEL}"
    )
    if not no_cache and cache_bin.is_file() and os.access(cache_bin, os.X_OK):
        try:
            os.utime(cache_bin, None)
        except OSError:
            pass
        return cache_bin

    # Stage only ir + diag + syntax .mojoc layers BEFORE acquiring compile lock (zero -I src).
    stage_dir, _timings = ensure_staged_layers(
        repo_root=REPO_ROOT,
        mojo_bin=mojo_bin,
        env=env,
        mojo_ver=mojo_ver,
        env_dir=env_dir,
        env_hash=env_hash,
        requested_layers=TRANSITIVE_SUBPKGS,
    )

    with _open_compile_lock() as lock_fh:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
        if not no_cache and cache_bin.is_file() and os.access(cache_bin, os.X_OK):
            return cache_bin

        tmp_bin = BIN_CACHE_DIR / f".{cache_bin.name}.tmp.{os.getpid()}"
        include_args = ["-I", str(stage_dir)]

        rpath_args: list[str] = []
        if sys.platform == "darwin":
            rpath_args = [
                "-Xlinker",
                "-rpath",
                "-Xlinker",
                "@executable_path/../.pixi/envs/default/lib",
            ]

        t0 = time.monotonic()
        try:
            build_proc = subprocess.run(
                [
                    mojo_bin,
                    "build",
                    f"-O{CORPUS_OPT_LEVEL}",
                    "--Werror",
                    "-j",
                    COMPILE_JOBS,
                    *rpath_args,
                    *include_args,
                    str(PARSE_CORPUS_SRC),
                    "-o",
                    str(tmp_bin),
                ],
                cwd=REPO_ROOT,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            build_dt = time.monotonic() - t0
            combined = f"{build_proc.stdout}\n{build_proc.stderr}"
            if (
                build_proc.returncode != 0
                or WARNING_RE.search(combined)
                or not tmp_bin.is_file()
            ):
                if build_proc.stdout:
                    sys.stdout.write(build_proc.stdout)
                if build_proc.stderr:
                    sys.stderr.write(build_proc.stderr)
                raise RuntimeError("Corpus runner build FAILED.")
            os.chmod(tmp_bin, 0o755)
            os.replace(tmp_bin, cache_bin)
            _evict_bin_cache(BIN_CACHE_DIR, protect={cache_bin})
            if not quiet:
                print(f"Built parse_corpus in {build_dt:.2f}s (cached).")
        finally:
            try:
                if tmp_bin.exists():
                    tmp_bin.unlink()
            except OSError:
                pass

    return cache_bin


def collect_corpus_files() -> list[Path]:
    all_files: list[Path] = []
    for label, root, expected_min in CORPUS_ROOTS:
        if not root.is_dir():
            raise RuntimeError(f"missing external corpus directory ({label}): {root}")
        found: list[Path] = []
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames.sort()
            for name in sorted(filenames):
                if name.endswith(".mojo") or name.endswith(".🔥"):
                    found.append(Path(dirpath) / name)
        if len(found) < expected_min:
            raise RuntimeError(
                f"corpus count mismatch for {label}: found {len(found)} < expected {expected_min}"
            )
        print(f"  Discovered {len(found):>3} files in {label} ({root})")
        all_files.extend(found)
    return all_files


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run external read-only Mojo corpus parse validation."
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Bypass cached parse_corpus binary and force fresh compile",
    )
    parser.add_argument("-q", "--quiet", action="store_true", help="Quiet output")
    args = parser.parse_args()

    mojo_bin, env = resolve_mojo_env()
    files = collect_corpus_files()
    print(f"Total corpus files to parse: {len(files)}")

    try:
        runner_bin = _ensure_cached_runner(mojo_bin, env, args.no_cache, args.quiet)
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    with tempfile.TemporaryDirectory(prefix="mo_check_corpus_") as tmp_str:
        tmp_dir = Path(tmp_str)
        list_file = tmp_dir / "corpus_paths.txt"
        list_file.write_text("\n".join(str(p) for p in files) + "\n", encoding="utf-8")

        t1 = time.monotonic()
        run_proc = subprocess.run(
            [str(runner_bin), "--list", str(list_file)],
            cwd=REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        run_dt = time.monotonic() - t1
        if run_proc.stdout:
            sys.stdout.write(run_proc.stdout)
        if run_proc.stderr:
            sys.stderr.write(run_proc.stderr)
        if run_proc.returncode != 0:
            print(f"Corpus parse FAILED after {run_dt:.2f}s.", file=sys.stderr)
            return 1
        print(f"Corpus parse PASSED ({len(files)}/{len(files)} files in {run_dt:.2f}s).")

    return 0


if __name__ == "__main__":
    sys.exit(main())
