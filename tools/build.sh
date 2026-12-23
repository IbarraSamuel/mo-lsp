#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

if [[ -x "${REPO_ROOT}/.pixi/envs/default/bin/mojo" ]]; then
  PIXI_ENV="${REPO_ROOT}/.pixi/envs/default"
  export PATH="${PIXI_ENV}/bin:${PATH}"
  export CONDA_PREFIX="${PIXI_ENV}"
  export MODULAR_HOME="${PIXI_ENV}/share/max"
  MOJO_BIN="${PIXI_ENV}/bin/mojo"
elif command -v mojo >/dev/null 2>&1; then
  MOJO_BIN="$(command -v mojo)"
else
  echo "error: unable to locate mojo binary (run 'pixi install' first)" >&2
  exit 1
fi

export PYTHONDONTWRITEBYTECODE=1

exec python3 -B - "${REPO_ROOT}" "${MOJO_BIN}" "$@" <<'PY'
from __future__ import annotations

import fcntl
import hashlib
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT_ARG = Path(sys.argv[1]).resolve()
TOOLS_DIR = REPO_ROOT_ARG / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from layer_cache import (
    BIN_CACHE_DIR,
    WARNING_RE,
    compute_env_hash,
    discover_layer_dag,
    ensure_staged_layers,
    evict_bin_cache,
    get_mojo_version,
    open_compile_lock,
    resolve_env_dir,
)

COMPILE_JOBS = "4"


def usage() -> str:
    return (
        "Usage: tools/build.sh [options]\n"
        "Options:\n"
        "  --lsp             Build bin/mo-lsp (cmd/mo_lsp_cli.mojo with -D MO_CHECK_STRICT_INVARIANTS=False)\n"
        "  --dev             Build with -O2 (default, empirically fastest cold compile+run)\n"
        "  --release         Build with -O3 (opt-in full release optimization)\n"
        "  -O1|-O2|-O3       Explicit optimization level (-O0 is forbidden)\n"
        "  -o, --out <path>  Output binary path (default: bin/mo-check, or bin/mo-lsp with --lsp)\n"
        "  -f, --force       Force fresh rebuild under compile lock (bypass binary cache read)\n"
        "  --force-layers    Force re-precompilation of all .mojoc layers\n"
        "  --print-src-sha   Print deterministic SHA-256 of src/**/*.mojo and cmd/**/*.mojo and exit\n"
        "  -h, --help        Show this help message\n"
    )


def parse_args(
    argv: list[str], repo_root: Path
) -> tuple[int, Path, bool, bool, bool, bool] | None:
    opt_level = 2
    out_path: Path | None = None
    force = False
    force_layers = False
    print_src_sha = False
    build_lsp = False

    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg in ("-h", "--help"):
            print(usage(), end="")
            return None
        elif arg == "--lsp":
            build_lsp = True
            i += 1
        elif arg == "--dev":
            opt_level = 2
            i += 1
        elif arg == "--release":
            opt_level = 3
            i += 1
        elif arg == "-O0":
            print(
                "error: -O0 is forbidden (blows up generic IR); use -O1, -O2, or -O3",
                file=sys.stderr,
            )
            sys.exit(2)
        elif arg in ("-O1", "-O2", "-O3"):
            opt_level = int(arg[2:])
            i += 1
        elif arg in ("-o", "--out"):
            if i + 1 >= len(argv):
                print(f"error: missing value for {arg}", file=sys.stderr)
                sys.exit(2)
            p = Path(argv[i + 1])
            out_path = p if p.is_absolute() else (repo_root / p)
            i += 2
        elif arg in ("-f", "--force"):
            force = True
            i += 1
        elif arg == "--force-layers":
            force = True
            force_layers = True
            i += 1
        elif arg == "--print-src-sha":
            print_src_sha = True
            i += 1
        else:
            print(f"error: unknown option '{arg}'", file=sys.stderr)
            sys.exit(2)

    if out_path is None:
        out_path = repo_root / "bin" / ("mo-lsp" if build_lsp else "mo-check")

    return opt_level, out_path, force, force_layers, print_src_sha, build_lsp


def compute_src_sha256(repo_root: Path) -> str:
    rel_files: list[tuple[str, Path]] = []
    for base_name in ("src", "cmd"):
        base_dir = repo_root / base_name
        if not base_dir.is_dir():
            continue
        for root, dirs, files in os.walk(base_dir):
            dirs.sort()
            root_path = Path(root)
            for name in sorted(files):
                if name.endswith(".mojo") or name.endswith(".🔥"):
                    p = root_path / name
                    rel_posix = p.relative_to(repo_root).as_posix()
                    rel_files.append((rel_posix, p))
    rel_files.sort(key=lambda item: item[0])

    h = hashlib.sha256()
    for rel_posix, p in rel_files:
        h.update(rel_posix.encode("utf-8"))
        h.update(b"\x00")
        h.update(p.read_bytes())
        h.update(b"\x00")
    return h.hexdigest()


def _install_from_cache(
    cache_bin: Path, out_path: Path, stamp_path: Path, expected_stamp: str
) -> bool:
    if not cache_bin.is_file():
        return False
    pid = os.getpid()
    out_dir = out_path.parent
    tmp_bin = out_dir / f".{out_path.name}.tmp.{pid}"
    tmp_stamp = out_dir / f".{out_path.name}.opt.tmp.{pid}"
    try:
        try:
            os.utime(cache_bin, None)
        except OSError:
            pass
        shutil.copyfile(cache_bin, tmp_bin)
        os.chmod(tmp_bin, 0o755)
        os.utime(tmp_bin, None)
        tmp_stamp.write_text(expected_stamp, encoding="utf-8")
        os.replace(tmp_bin, out_path)
        os.replace(tmp_stamp, stamp_path)
        return True
    except OSError:
        for p in (tmp_bin, tmp_stamp):
            try:
                if p.exists():
                    p.unlink()
            except OSError:
                pass
        return False


def _cache_entry_valid(cache_bin: Path, cache_meta: Path, expected_meta: str) -> bool:
    if not cache_bin.is_file() or not cache_meta.is_file():
        return False
    try:
        return cache_meta.read_text(encoding="utf-8") == expected_meta
    except OSError:
        return False


def main() -> int:
    repo_root = REPO_ROOT_ARG
    mojo_bin = sys.argv[2]
    parsed = parse_args(sys.argv[3:], repo_root)
    if parsed is None:
        return 0
    opt_level, out_path, force, force_layers, print_src_sha, build_lsp = parsed

    src_dir = repo_root / "src"
    if not src_dir.is_dir():
        print(f"error: src directory not found: {src_dir}", file=sys.stderr)
        return 1

    src_sha256 = compute_src_sha256(repo_root)
    if print_src_sha:
        print(src_sha256)
        return 0

    bin_name = "mo-lsp" if build_lsp else "mo-check"
    entry_mojo = repo_root / "cmd" / ("mo_lsp_cli.mojo" if build_lsp else "mo_check_cli.mojo")
    if not entry_mojo.is_file():
        print(f"error: entrypoint not found: {entry_mojo}", file=sys.stderr)
        return 1

    out_dir = out_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp_path = out_dir / f".{out_path.name}.opt"

    env = os.environ.copy()
    mojo_ver = get_mojo_version(mojo_bin, env, repo_root)
    env_dir = resolve_env_dir(mojo_bin, env)
    env_hash = compute_env_hash(mojo_ver, env_dir)
    if build_lsp:
        expected_stamp = (
            f"target={bin_name}\n"
            f"strict_invariants=False\n"
            f"opt=O{opt_level}\n"
            f"mojo={mojo_ver}\n"
            f"env={env_dir}\n"
            f"src_sha256={src_sha256}\n"
        )
    else:
        expected_stamp = (
            f"opt=O{opt_level}\n"
            f"mojo={mojo_ver}\n"
            f"env={env_dir}\n"
            f"src_sha256={src_sha256}\n"
        )
    expected_meta = f"mojo={mojo_ver}\nenv={env_dir}\n"

    BIN_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_bin = BIN_CACHE_DIR / f"{bin_name}-{src_sha256}-{env_hash}-O{opt_level}"
    cache_meta = BIN_CACHE_DIR / f"{bin_name}-{src_sha256}-{env_hash}-O{opt_level}.meta"

    # Fast O(1) path when --force is NOT set (no compile lock needed on hit).
    if not force:
        if out_path.is_file() and stamp_path.is_file():
            try:
                if stamp_path.read_text(encoding="utf-8") == expected_stamp:
                    return 0
            except OSError:
                pass
        if _cache_entry_valid(cache_bin, cache_meta, expected_meta):
            if _install_from_cache(cache_bin, out_path, stamp_path, expected_stamp):
                return 0

    # Precompile & stage per-layer .mojoc packages BEFORE acquiring build lock (avoids flock deadlock).
    dag = discover_layer_dag(src_dir)
    include_args: list[str]
    if dag:
        try:
            stage_dir, _timings = ensure_staged_layers(
                repo_root=repo_root,
                mojo_bin=mojo_bin,
                env=env,
                mojo_ver=mojo_ver,
                env_dir=env_dir,
                env_hash=env_hash,
                requested_layers=None,
                force=force_layers,
            )
        except RuntimeError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        include_args = ["-I", str(stage_dir)]
    else:
        include_args = ["-I", str(src_dir)]

    # Acquire exclusive compile lock (8 GiB RAM swap guard) around heavy mojo build.
    with open_compile_lock() as lock_fh:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)

        # Double-check local & shared cache after acquiring lock.
        if not force:
            if out_path.is_file() and stamp_path.is_file():
                try:
                    if stamp_path.read_text(encoding="utf-8") == expected_stamp:
                        return 0
                except OSError:
                    pass
            if _cache_entry_valid(cache_bin, cache_meta, expected_meta):
                if _install_from_cache(cache_bin, out_path, stamp_path, expected_stamp):
                    return 0

        pid = os.getpid()
        tmp_bin = out_dir / f".{out_path.name}.tmp.{pid}"
        tmp_stamp = out_dir / f".{out_path.name}.opt.tmp.{pid}"
        tmp_cache_bin = (
            BIN_CACHE_DIR / f".{bin_name}-{src_sha256}-{env_hash}-O{opt_level}.tmp.{pid}"
        )
        tmp_cache_meta = (
            BIN_CACHE_DIR
            / f".{bin_name}-{src_sha256}-{env_hash}-O{opt_level}.meta.tmp.{pid}"
        )
        try:
            rpath_args: list[str] = []
            if sys.platform == "darwin":
                rpath_args = [
                    "-Xlinker",
                    "-rpath",
                    "-Xlinker",
                    "@executable_path/../.pixi/envs/default/lib",
                ]
            define_args: list[str] = (
                ["-D", "MO_CHECK_STRICT_INVARIANTS=False"] if build_lsp else []
            )
            cmd = [
                mojo_bin,
                "build",
                f"-O{opt_level}",
                "--Werror",
                "-j",
                COMPILE_JOBS,
                *define_args,
                *rpath_args,
                *include_args,
                str(entry_mojo),
                "-o",
                str(tmp_bin),
            ]
            proc = subprocess.run(
                cmd, cwd=repo_root, env=env, capture_output=True, text=True, check=False
            )
            if proc.stdout:
                sys.stdout.write(proc.stdout)
            if proc.stderr:
                sys.stderr.write(proc.stderr)

            combined = f"{proc.stdout}\n{proc.stderr}"
            if proc.returncode != 0:
                return proc.returncode or 1
            if WARNING_RE.search(combined):
                print(
                    "error: compiler/linker warnings detected during build",
                    file=sys.stderr,
                )
                return 1
            if not tmp_bin.is_file():
                print("error: mojo build did not produce output binary", file=sys.stderr)
                return 1

            os.chmod(tmp_bin, 0o755)
            try:
                shutil.copyfile(tmp_bin, tmp_cache_bin)
                os.chmod(tmp_cache_bin, 0o755)
                tmp_cache_meta.write_text(expected_meta, encoding="utf-8")
                os.replace(tmp_cache_bin, cache_bin)
                os.replace(tmp_cache_meta, cache_meta)
                evict_bin_cache(BIN_CACHE_DIR, protect={cache_bin, cache_meta})
            except OSError:
                pass

            os.utime(tmp_bin, None)
            tmp_stamp.write_text(expected_stamp, encoding="utf-8")
            os.replace(tmp_bin, out_path)
            os.replace(tmp_stamp, stamp_path)
        finally:
            for p in (tmp_bin, tmp_stamp, tmp_cache_bin, tmp_cache_meta):
                try:
                    if p.exists():
                        p.unlink()
                except OSError:
                    pass

    return 0


if __name__ == "__main__":
    sys.exit(main())
PY
