#!/usr/bin/env python3
"""Non-destructive Mojo formatting check using an isolated temporary directory."""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
BIN_CACHE_DIR = Path("/tmp/mo_check_bin_cache")
FMT_CACHE_PATH = BIN_CACHE_DIR / "fmt_clean.json"
FMT_CACHE_MAX_ENTRIES = 2000
CHECK_ROOTS = (
    REPO_ROOT / "src",
    REPO_ROOT / "cmd",
    REPO_ROOT / "tests" / "unit",
    REPO_ROOT / "tests" / "differential" / "fixtures" / "positive",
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


def _safe_rel(path: Path) -> Path:
    try:
        return path.relative_to(REPO_ROOT)
    except ValueError:
        return path


def scan_mojo_files() -> tuple[list[Path], list[str]]:
    files: list[Path] = []
    errors: list[str] = []
    visited_dirs: set[str] = set()

    for base in CHECK_ROOTS:
        if base.is_symlink() and not base.exists():
            errors.append(f"broken symlink under format root: {_safe_rel(base)}")
            continue
        if not base.exists():
            continue
        if not base.is_dir():
            if base.name.endswith(".🔥"):
                errors.append(
                    f".🔥 extension unsupported by mojo format; rename to .mojo: {_safe_rel(base)}"
                )
            elif base.suffix == ".mojo" and base.is_file():
                files.append(base)
            continue

        real_base = os.path.realpath(base)
        if real_base in visited_dirs:
            continue
        visited_dirs.add(real_base)

        for root, dirs, names in os.walk(base, followlinks=True):
            kept_dirs: list[str] = []
            for d in sorted(dirs):
                d_path = Path(root) / d
                if d_path.is_symlink() and not d_path.exists():
                    errors.append(
                        f"broken symlink under format root: {_safe_rel(d_path)}"
                    )
                    continue
                real_d = os.path.realpath(d_path)
                if real_d in visited_dirs:
                    continue
                visited_dirs.add(real_d)
                kept_dirs.append(d)
            dirs[:] = kept_dirs

            for name in sorted(names):
                p = Path(root) / name
                if p.is_symlink() and not p.exists():
                    errors.append(
                        f"broken symlink under format root: {_safe_rel(p)}"
                    )
                    continue
                if not p.exists():
                    errors.append(
                        f"missing path under format root: {_safe_rel(p)}"
                    )
                    continue
                if name.endswith(".🔥"):
                    errors.append(
                        f".🔥 extension unsupported by mojo format; rename to .mojo: {_safe_rel(p)}"
                    )
                    continue
                if name.endswith(".mojo"):
                    if not p.is_file():
                        errors.append(
                            f"non-regular .mojo path under format root: {_safe_rel(p)}"
                        )
                        continue
                    files.append(p)

    return sorted(files), errors


def collect_mojo_files() -> list[Path]:
    files, _errors = scan_mojo_files()
    return files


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


def _load_clean_cache(mojo_ver: str) -> dict[str, int]:
    """Load mapping of clean file SHA-256 -> last-seen counter for active mojo_ver."""
    if not FMT_CACHE_PATH.is_file():
        return {}
    try:
        payload = json.loads(FMT_CACHE_PATH.read_text(encoding="utf-8"))
        if (
            not isinstance(payload, dict)
            or payload.get("mojo_version") != mojo_ver
            or not isinstance(payload.get("clean_sha256"), list)
        ):
            return {}
        return {
            h: idx
            for idx, h in enumerate(payload["clean_sha256"])
            if isinstance(h, str)
        }
    except (OSError, json.JSONDecodeError):
        return {}


def _save_clean_cache(mojo_ver: str, clean_hashes: dict[str, int]) -> None:
    try:
        BIN_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        ordered = [
            h
            for h, _ in sorted(clean_hashes.items(), key=lambda kv: kv[1])[
                -FMT_CACHE_MAX_ENTRIES:
            ]
        ]
        tmp_path = BIN_CACHE_DIR / f".fmt_clean.json.tmp.{os.getpid()}"
        tmp_path.write_text(
            json.dumps({"mojo_version": mojo_ver, "clean_sha256": ordered}) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp_path, FMT_CACHE_PATH)
    except OSError:
        pass


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Non-destructive Mojo formatting check with incremental content-hash cache."
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Bypass /tmp/mo_check_bin_cache/fmt_clean.json and format-check all files.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv if argv is not None else [])

    files, scan_errors = scan_mojo_files()
    if scan_errors:
        for err in scan_errors:
            print(f"Format check FAILED: {err}", file=sys.stderr)
        return 1

    mojo_bin, env = resolve_mojo_env()
    if not files:
        print("Format check PASSED (0 Mojo files to check).")
        return 0

    mojo_ver = _get_mojo_version(mojo_bin, env)
    clean_cache: dict[str, int] = {} if args.no_cache else _load_clean_cache(mojo_ver)
    next_tick = (max(clean_cache.values()) + 1) if clean_cache else 1

    to_check: list[tuple[Path, str]] = []
    cached_count = 0
    for orig in files:
        if not orig.exists() or not orig.is_file():
            print(
                f"Format check FAILED: unreadable or broken path: {_safe_rel(orig)}",
                file=sys.stderr,
            )
            return 1
        try:
            raw_bytes = orig.read_bytes()
        except OSError as exc:
            print(
                f"Format check FAILED: unreadable path {_safe_rel(orig)}: {exc}",
                file=sys.stderr,
            )
            return 1
        file_sha = hashlib.sha256(raw_bytes).hexdigest()
        if not args.no_cache and file_sha in clean_cache:
            clean_cache[file_sha] = next_tick
            next_tick += 1
            cached_count += 1
        else:
            to_check.append((orig, file_sha))

    if not to_check:
        if not args.no_cache:
            _save_clean_cache(mojo_ver, clean_cache)
        print(
            f"Format check PASSED ({len(files)} file(s) clean) [{cached_count} cached]."
        )
        return 0

    with tempfile.TemporaryDirectory(prefix="mo_check_fmt_") as tmp_str:
        tmp_dir = Path(tmp_str)
        pairs: list[tuple[Path, Path, str]] = []
        for orig, file_sha in to_check:
            rel = orig.relative_to(REPO_ROOT)
            copy_path = tmp_dir / rel
            copy_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(orig, copy_path)
            pairs.append((orig, copy_path, file_sha))

        proc = subprocess.run(
            [mojo_bin, "format", "-q", str(tmp_dir)],
            cwd=REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            if proc.stdout:
                sys.stdout.write(proc.stdout)
            if proc.stderr:
                sys.stderr.write(proc.stderr)
            print(
                f"Format check FAILED: 'mojo format' exited with {proc.returncode}.",
                file=sys.stderr,
            )
            return 1

        diffs_found = False
        newly_clean: list[str] = []
        for orig, copy_path, file_sha in pairs:
            orig_text = orig.read_text(encoding="utf-8")
            fmt_text = copy_path.read_text(encoding="utf-8")
            if orig_text != fmt_text:
                diffs_found = True
                rel = orig.relative_to(REPO_ROOT)
                diff = difflib.unified_diff(
                    orig_text.splitlines(keepends=True),
                    fmt_text.splitlines(keepends=True),
                    fromfile=str(rel),
                    tofile=f"{rel} (formatted)",
                )
                sys.stderr.writelines(diff)
            else:
                newly_clean.append(file_sha)

        if newly_clean:
            for h in newly_clean:
                clean_cache[h] = next_tick
                next_tick += 1
            if not args.no_cache:
                _save_clean_cache(mojo_ver, clean_cache)

        if diffs_found:
            print("Format check FAILED. Run: pixi run format", file=sys.stderr)
            return 1

    suffix = f" [{cached_count} cached]." if cached_count else "."
    print(f"Format check PASSED ({len(files)} file(s) clean){suffix}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
