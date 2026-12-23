#!/usr/bin/env python3
"""Read-only live .mojoc corpus decode integration runner (active std.mojoc + motoml + mostra + layout + max + runtime skewed strata.mojoc)."""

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

INTEGRATION_DIR = Path(__file__).resolve().parent
if str(INTEGRATION_DIR) not in sys.path:
    sys.path.insert(0, str(INTEGRATION_DIR))
from synthetic_mojoc import (
    ensure_cached_precompiled_package,
    write_skewed_strata_mojoc,
)

REPO_ROOT = INTEGRATION_DIR.parents[1]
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

DECODE_CORPUS_SRC = INTEGRATION_DIR / "decode_mojoc_corpus.mojo"
COMPILE_JOBS = "4"
DECODE_OPT_LEVEL = 2
TRANSITIVE_SUBPKGS = ("ir", "diag", "mojoc")
MOTOML_SRC_DIR = Path("/Users/samuel/coding/mojo/motoml/src")
EXTERNAL_MOJOC_ARTIFACTS: tuple[tuple[str, Path], ...] = (
    ("mostra", Path("/Users/samuel/coding/mojo/mostra/package/mostra.mojoc")),
    ("layout", Path("/Users/samuel/coding/mojo/mnist_mojo/.pixi/envs/default/lib/mojo/layout.mojoc")),
    ("max", Path("/Users/samuel/coding/mojo/mnist_mojo/.pixi/envs/default/lib/mojo/max.mojoc")),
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
    h.update(f"deps={deps_sha}\nmojo={mojo_ver}\nenv={env_dir}\nopt=O{DECODE_OPT_LEVEL}\n".encode("utf-8"))
    h.update(DECODE_CORPUS_SRC.read_bytes())
    cache_key = h.hexdigest()[:24]

    BIN_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_bin = (
        BIN_CACHE_DIR
        / f"decode_mojoc_corpus-{cache_key}-{env_hash}-O{DECODE_OPT_LEVEL}"
    )
    if not no_cache and cache_bin.is_file() and os.access(cache_bin, os.X_OK):
        try:
            os.utime(cache_bin, None)
        except OSError:
            pass
        return cache_bin

    # Stage only ir + diag + mojoc .mojoc layers BEFORE acquiring compile lock (zero -I src).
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
                    f"-O{DECODE_OPT_LEVEL}",
                    "--Werror",
                    "-j",
                    COMPILE_JOBS,
                    *rpath_args,
                    *include_args,
                    str(DECODE_CORPUS_SRC),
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
                raise RuntimeError("Mojoc corpus runner build FAILED.")
            os.chmod(tmp_bin, 0o755)
            os.replace(tmp_bin, cache_bin)
            _evict_bin_cache(BIN_CACHE_DIR, protect={cache_bin})
            if not quiet:
                print(f"Built decode_mojoc_corpus in {build_dt:.2f}s (cached).")
        finally:
            try:
                if tmp_bin.exists():
                    tmp_bin.unlink()
            except OSError:
                pass

    return cache_bin


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run read-only live .mojoc corpus decode validation."
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Bypass cached decode_mojoc_corpus binary and force fresh compile",
    )
    parser.add_argument("-q", "--quiet", action="store_true", help="Quiet output")
    args = parser.parse_args()

    mojo_bin, env = resolve_mojo_env()
    if not MOTOML_SRC_DIR.is_dir():
        print(f"error: missing motoml source dir: {MOTOML_SRC_DIR}", file=sys.stderr)
        return 1
    try:
        motoml_pkg_dir = ensure_cached_precompiled_package(
            "motoml", MOTOML_SRC_DIR, mojo_bin, env, cache_root=BIN_CACHE_DIR
        )
    except (OSError, RuntimeError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    motoml_mojoc = motoml_pkg_dir / "motoml.mojoc"

    resolved_artifacts: list[tuple[str, Path]] = [("motoml", motoml_mojoc)]
    for label, path in EXTERNAL_MOJOC_ARTIFACTS:
        if not path.is_file():
            print(f"error: missing external .mojoc artifact ({label}): {path}", file=sys.stderr)
            return 1
        resolved_artifacts.append((label, path))

    try:
        runner_bin = _ensure_cached_runner(mojo_bin, env, args.no_cache, args.quiet)
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    with tempfile.TemporaryDirectory(prefix="mo_check_mojoc_") as tmp_str:
        tmp_dir = Path(tmp_str)
        skewed_strata_path = write_skewed_strata_mojoc(tmp_dir / "strata.mojoc")

        t1 = time.monotonic()
        run_proc = subprocess.run(
            [
                str(runner_bin),
                *(str(p) for _, p in resolved_artifacts),
                str(skewed_strata_path),
            ],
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
            print(f"Mojoc corpus decode FAILED after {run_dt:.2f}s.", file=sys.stderr)
            return 1
        print(f"Mojoc corpus decode PASSED (6/6 .mojoc artifacts in {run_dt:.2f}s).")

    return 0


if __name__ == "__main__":
    sys.exit(main())
