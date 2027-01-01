#!/usr/bin/env python3
"""Build driver for `bin/mo-check`, `bin/mo-lsp`, and `bin/mo-fmt`."""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import fcntl
import os
import re
import subprocess
from pathlib import Path

TARGET_CPU_RE = re.compile(r"^[A-Za-z0-9._-]+$", re.ASCII)


def resolve_target_cpu() -> str:
    raw = (os.environ.get("MO_V4_TARGET_CPU") or "").strip()
    if not raw:
        return ""
    if not TARGET_CPU_RE.fullmatch(raw) or raw.startswith("-"):
        raise ValueError(
            f"invalid MO_V4_TARGET_CPU '{raw}': expected ^[A-Za-z0-9._-]+$ without leading '-'"
        )
    return raw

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
)


def build_target(
    repo_root: Path,
    target_name: str,
    entry_rel: str,
    opt_level: int,
    force: bool,
    force_layers: bool,
    target_cpu: str = "",
) -> int:
    entry = repo_root / entry_rel
    if not entry.is_file():
        print(f"error: entrypoint not found: {entry}", file=sys.stderr)
        return 1

    mojo_bin, env = resolve_mojo_env(repo_root)
    mojo_ver = get_mojo_version(mojo_bin, env, repo_root)
    env_dir = resolve_env_dir(mojo_bin, env)
    env_hash = compute_env_hash(mojo_ver, env_dir)

    stage_dir, _ = ensure_staged_layers(
        repo_root,
        mojo_bin,
        env,
        mojo_ver,
        env_dir,
        env_hash,
        force=force_layers,
        verbose=True,
    )

    out_dir = repo_root / "bin"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_bin = out_dir / target_name
    tmp_bin = out_dir / f".{target_name}.tmp.{os.getpid()}"
    opt_file = out_dir / f".{target_name}.opt"
    tmp_opt = out_dir / f".{target_name}.opt.tmp.{os.getpid()}"

    with open_compile_lock() as lock_fh:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
        try:
            cmd = [
                mojo_bin,
                "build",
                f"-O{opt_level}",
                "--Werror",
                "-j",
                "4",
            ]
            if target_cpu:
                cmd.extend(["--target-cpu", target_cpu])
            cmd.extend(
                [
                    "-I",
                    str(stage_dir),
                    str(entry),
                    "-o",
                    str(tmp_bin),
                ]
            )
            proc = subprocess.run(
                cmd, cwd=repo_root, env=env, capture_output=True, text=True, check=False
            )
            if proc.stdout:
                sys.stdout.write(proc.stdout)
            if proc.stderr:
                sys.stderr.write(proc.stderr)
            if proc.returncode != 0:
                return proc.returncode or 1
            if WARNING_RE.search(f"{proc.stdout}\n{proc.stderr}"):
                print(f"error: warnings during build of {target_name}", file=sys.stderr)
                return 1
            os.chmod(tmp_bin, 0o755)
            tmp_opt.write_text(f"-O{opt_level}\n", encoding="utf-8")
            os.replace(tmp_bin, out_bin)
            os.replace(tmp_opt, opt_file)
        finally:
            if tmp_bin.exists():
                tmp_bin.unlink()
            if tmp_opt.exists():
                tmp_opt.unlink()

    cpu_note = f", target-cpu={target_cpu}" if target_cpu else ""
    print(f"Built {out_bin} (-O{opt_level}{cpu_note})")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Build mo-lsp v4 binaries")
    parser.add_argument("--lsp", action="store_true", help="Build bin/mo-lsp")
    parser.add_argument("--fmt", action="store_true", help="Build bin/mo-fmt")
    parser.add_argument(
        "--all",
        action="store_true",
        help="Build mo-check, mo-lsp, and mo-fmt",
    )
    parser.add_argument("--release", action="store_true", help="Use -O3 instead of -O2")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--force-layers", action="store_true")
    args = parser.parse_args()

    try:
        target_cpu = resolve_target_cpu()
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    repo_root = TOOLS_DIR.parent
    opt_level = 3 if args.release else 2

    targets: list[tuple[str, str]] = []
    if args.all:
        targets = [
            ("mo-check", "cmd/mo_check_cli.mojo"),
            ("mo-lsp", "cmd/mo_lsp_cli.mojo"),
            ("mo-fmt", "cmd/mo_fmt_cli.mojo"),
        ]
    elif args.lsp or args.fmt:
        if args.lsp:
            targets.append(("mo-lsp", "cmd/mo_lsp_cli.mojo"))
        if args.fmt:
            targets.append(("mo-fmt", "cmd/mo_fmt_cli.mojo"))
    else:
        targets = [("mo-check", "cmd/mo_check_cli.mojo")]

    for name, entry in targets:
        rc = build_target(
            repo_root,
            name,
            entry,
            opt_level,
            args.force,
            args.force_layers,
            target_cpu=target_cpu,
        )
        if rc != 0:
            return rc
    return 0


if __name__ == "__main__":
    sys.exit(main())
