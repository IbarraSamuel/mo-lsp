#!/usr/bin/env python3
"""M2b ModuleLoader, DeclMaterializer, bin/mo-check CLI, and lazy std parity gate."""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import fcntl
import hashlib
import json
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
    read_active_env_mpkg_info,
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

GATE_MOJO_SRC = REPO_ROOT / "tests" / "integration" / "check_m2_loader_gate.mojo"
MO_CHECK_BIN = REPO_ROOT / "bin" / "mo-check"
COMPILE_JOBS = "4"
# Empirically benchmarked (-O1 vs -O2 vs -O3, -j 4):
# -O2 matches tools/build.sh --dev and tools/run_tests.py for maximum shared Mojo cache reuse;
# cached run is ~0.35s.
GATE_OPT_LEVEL = 2
TRANSITIVE_SUBPKGS = ("ir", "diag", "syntax", "mojoc", "loader")

EXTERNAL_SRC_ROOTS = (
    Path("/Users/samuel/coding/mojo/motoml/src"),
    Path("/Users/samuel/coding/mojo/mostra/src"),
    Path("/Users/samuel/coding/mojo/mnist_mojo/src"),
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


def _compute_deps_sha256(src_dir: Path, subpkgs: tuple[str, ...]) -> str:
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


def _compute_gate_sha256(
    deps_sha256: str, gate_src: Path, mojo_ver: str, env_dir: str
) -> str:
    h = hashlib.sha256()
    h.update(f"deps={deps_sha256}\n".encode("utf-8"))
    h.update(f"mojo={mojo_ver}\n".encode("utf-8"))
    h.update(f"env={env_dir}\n".encode("utf-8"))
    h.update(f"opt=O{GATE_OPT_LEVEL}\n".encode("utf-8"))
    h.update(gate_src.name.encode("utf-8"))
    h.update(b"\x00")
    h.update(gate_src.read_bytes())
    h.update(b"\x00")
    return h.hexdigest()


def _ensure_cached_gate_binary(
    mojo_bin: str, env: dict[str, str], no_cache: bool = False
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
    deps_sha256 = _compute_deps_sha256(src_dir, TRANSITIVE_SUBPKGS)
    gate_sha = _compute_gate_sha256(deps_sha256, GATE_MOJO_SRC, mojo_ver, env_dir)

    BIN_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_bin = (
        BIN_CACHE_DIR
        / f"m2_loader_gate-{gate_sha[:24]}-{env_hash}-O{GATE_OPT_LEVEL}"
    )
    if not no_cache and cache_bin.is_file() and os.access(cache_bin, os.X_OK):
        try:
            os.utime(cache_bin, None)
        except OSError:
            pass
        return cache_bin

    # Stage only ir..loader .mojoc layers BEFORE acquiring compile lock (zero -I src).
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

        tmp_bin = (
            BIN_CACHE_DIR
            / f".m2_loader_gate-{gate_sha[:24]}-{env_hash}-O{GATE_OPT_LEVEL}.tmp.{os.getpid()}"
        )
        include_args = ["-I", str(stage_dir)]

        rpath_args: list[str] = []
        if sys.platform == "darwin":
            rpath_args = [
                "-Xlinker",
                "-rpath",
                "-Xlinker",
                "@executable_path/../.pixi/envs/default/lib",
            ]

        try:
            build_proc = subprocess.run(
                [
                    mojo_bin,
                    "build",
                    f"-O{GATE_OPT_LEVEL}",
                    "--Werror",
                    "-j",
                    COMPILE_JOBS,
                    *rpath_args,
                    *include_args,
                    str(GATE_MOJO_SRC),
                    "-o",
                    str(tmp_bin),
                ],
                cwd=REPO_ROOT,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            combined = f"{build_proc.stdout}\n{build_proc.stderr}"
            if build_proc.returncode != 0 or WARNING_RE.search(combined) or not tmp_bin.is_file():
                if build_proc.stdout:
                    sys.stdout.write(build_proc.stdout)
                if build_proc.stderr:
                    sys.stderr.write(build_proc.stderr)
                raise RuntimeError("M2b loader gate build FAILED.")
            os.chmod(tmp_bin, 0o755)
            os.replace(tmp_bin, cache_bin)
            _evict_bin_cache(BIN_CACHE_DIR, protect={cache_bin})
        finally:
            try:
                if tmp_bin.exists():
                    tmp_bin.unlink()
            except OSError:
                pass

    return cache_bin


def _run_mo_check_json(
    args: list[str], env: dict[str, str], expect_exit: int, label: str
) -> dict:
    proc = subprocess.run(
        [str(MO_CHECK_BIN), "--output-format", "json", *args],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != expect_exit:
        raise AssertionError(
            f"{label}: expected exit {expect_exit}, got {proc.returncode}\n"
            f"stdout={proc.stdout}\nstderr={proc.stderr}"
        )
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise AssertionError(f"{label}: invalid JSON stdout: {exc}\n{proc.stdout}") from exc


def verify_cli_live_mojoc_matrix(
    mojo_bin: str, env: dict[str, str], tmp_dir: Path, quiet: bool
) -> None:
    if not MO_CHECK_BIN.is_file():
        raise AssertionError(f"missing compiled binary: {MO_CHECK_BIN}")

    # 1. Active env std.mojoc (zero -I flags): std.collections + std.os.listdir + std.sys.exit
    active_f = tmp_dir / "active_std_test.mojo"
    active_f.write_text(
        "from std.collections import List, Dict, Optional\n"
        "from std.os import listdir\n"
        "from std.sys import exit\n"
        "def main():\n    pass\n",
        encoding="utf-8",
    )
    res_active = _run_mo_check_json([str(active_f)], env, 0, "active_std")
    assert res_active["summary"]["errors"] == 0, res_active

    # 2. Active 1.3.0 std.mojoc + precompiled motoml.mojoc + live mostra.mojoc
    active_std_dir_path = REPO_ROOT / ".pixi" / "envs" / "default" / "lib" / "mojo"
    active_std_dir = str(active_std_dir_path)
    _active_ver, _active_max, active_cksum_bytes = read_active_env_mpkg_info(REPO_ROOT)
    active_checksum = active_cksum_bytes.decode("ascii")
    mnist_dir = "/Users/samuel/coding/mojo/mnist_mojo/.pixi/envs/default/lib/mojo"
    motoml_dir = str(
        ensure_cached_precompiled_package(
            "motoml",
            Path("/Users/samuel/coding/mojo/motoml/src"),
            mojo_bin,
            env,
            cache_root=BIN_CACHE_DIR,
        )
    )
    mostra_pkg_dir = "/Users/samuel/coding/mojo/mostra/package"
    motoml_f = tmp_dir / "motoml_test.mojo"
    motoml_f.write_text(
        "import std\nimport motoml\nimport mostra\ndef main():\n    pass\n",
        encoding="utf-8",
    )
    res_motoml = _run_mo_check_json(
        [
            "-I",
            active_std_dir,
            "-I",
            motoml_dir,
            "-I",
            mostra_pkg_dir,
            "--expected-mlir-checksum",
            active_checksum,
            str(motoml_f),
        ],
        env,
        0,
        "motoml+mostra+active_std",
    )
    assert res_motoml["summary"]["errors"] == 0, res_motoml

    # 3. mnist_mojo layout.mojoc + max.mojoc (Mojo 1.3.0)
    max_f = tmp_dir / "max_layout_test.mojo"
    max_f.write_text(
        "import layout\nimport max\ndef main():\n    pass\n",
        encoding="utf-8",
    )
    res_max = _run_mo_check_json(
        [
            "-I",
            mnist_dir,
            "--expected-mlir-checksum",
            active_checksum,
            str(max_f),
        ],
        env,
        0,
        "layout+max",
    )
    assert res_max["summary"]["errors"] == 0, res_max

    # 3b. max.gpu.host (DeviceBuffer, DeviceContext) relative wildcard import + full mnist_mojo/src CLI check
    max_host_f = tmp_dir / "max_gpu_host_test.mojo"
    max_host_f.write_text(
        "from max.gpu.host import DeviceBuffer, DeviceContext\ndef main():\n    pass\n",
        encoding="utf-8",
    )
    res_max_host = _run_mo_check_json(
        [
            "-I",
            mnist_dir,
            "--expected-mlir-checksum",
            active_checksum,
            str(max_host_f),
        ],
        env,
        0,
        "max.gpu.host",
    )
    assert res_max_host["summary"]["errors"] == 0, res_max_host

    mnist_src_dir = "/Users/samuel/coding/mojo/mnist_mojo/src"
    res_mnist_src = _run_mo_check_json(
        [
            "-I",
            mnist_src_dir,
            "-I",
            mnist_dir,
            "--expected-mlir-checksum",
            active_checksum,
            mnist_src_dir,
        ],
        env,
        0,
        "mnist_mojo/src",
    )
    assert res_mnist_src["summary"]["errors"] == 0, res_mnist_src

    # 4. Self-contained runtime skewed strata.mojoc strict reject AND bypass (against active env std.mojoc)
    strata_dir_path = tmp_dir / "strata_skew"
    write_skewed_strata_mojoc(strata_dir_path / "strata.mojoc")
    strata_dir = str(strata_dir_path)
    strata_f = tmp_dir / "strata_test.mojo"
    strata_f.write_text("import strata\ndef main():\n    pass\n", encoding="utf-8")
    res_strata_strict = _run_mo_check_json(
        [
            "-I",
            active_std_dir,
            "-I",
            strata_dir,
            "--expected-mlir-checksum",
            active_checksum,
            str(strata_f),
        ],
        env,
        1,
        "strata_strict",
    )
    strict_codes = [d["code"] for d in res_strata_strict["diagnostics"]]
    assert "mpkg-incompatible-version" in strict_codes, strict_codes
    assert "import-not-found" not in strict_codes, strict_codes

    res_strata_bypass = _run_mo_check_json(
        [
            "-I",
            active_std_dir,
            "-I",
            strata_dir,
            "--expected-mlir-checksum",
            active_checksum,
            "--ignore-incompatible-precompiled-file-errors",
            str(strata_f),
        ],
        env,
        1,
        "strata_bypass",
    )
    bypass_codes = [d["code"] for d in res_strata_bypass["diagnostics"]]
    assert "mpkg-incompatible-version" not in bypass_codes, bypass_codes
    assert "import-not-found" not in bypass_codes, bypass_codes
    assert any(c.startswith("mlir-") for c in bypass_codes), bypass_codes

    if not quiet:
        print("  PASS bin/mo-check CLI live 6-.mojoc artifact matrix + max.gpu.host + mnist_mojo/src")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run M2b loader/CLI/std parity gate.")
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Bypass cached m2_loader_gate binary and force fresh compile",
    )
    parser.add_argument("-q", "--quiet", action="store_true", help="Quiet output")
    args = parser.parse_args()

    for p in EXTERNAL_SRC_ROOTS:
        if not p.is_dir():
            print(f"error: missing external source root: {p}", file=sys.stderr)
            return 1

    mojo_bin, env = resolve_mojo_env()
    with tempfile.TemporaryDirectory(prefix="mo_check_m2b_") as tmp_str:
        tmp_dir = Path(tmp_str)
        verify_cli_live_mojoc_matrix(mojo_bin, env, tmp_dir, args.quiet)

        t0 = time.monotonic()
        try:
            gate_bin = _ensure_cached_gate_binary(mojo_bin, env, no_cache=args.no_cache)
        except RuntimeError as exc:
            print(str(exc), file=sys.stderr)
            return 1

        run_proc = subprocess.run(
            [str(gate_bin), *(str(p) for p in EXTERNAL_SRC_ROOTS)],
            cwd=REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        dt = time.monotonic() - t0
        if run_proc.stdout and (not args.quiet or run_proc.returncode != 0):
            sys.stdout.write(run_proc.stdout)
        if run_proc.stderr:
            sys.stderr.write(run_proc.stderr)
        if run_proc.returncode != 0:
            print(f"M2b loader gate FAILED after {dt:.2f}s.", file=sys.stderr)
            return 1
        print(f"M2b loader & CLI gate PASSED ({dt:.2f}s).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
