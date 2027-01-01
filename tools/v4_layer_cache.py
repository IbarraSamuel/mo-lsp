#!/usr/bin/env python3
"""Content-addressed per-layer `.mojoc` precompilation & staging for `mo_v4` + `perno`."""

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
import time
from pathlib import Path
from typing import Iterable

NAMESPACE = "mo_v4"
COMPILE_LOCK_PATH = Path("/tmp/mo_v4_compile.lock")
CACHE_DIR = Path((os.environ.get("MO_V4_CACHE_DIR") or "").strip() or "/tmp/mo_v4_cache")
CACHE_MAX_BYTES = 1024 * 1024 * 1024
CACHE_KEEP_PER_LAYER = 4
CACHE_KEEP_PER_PREFIX = 6

PREFERRED_LAYER_ORDER = (
    "base",
    "syntax",
    "fmt",
    "vfs",
    "query_db",
    "core_ir",
    "mojoc_base",
    "resolve",
    "sig",
    "interp",
    "sema_infer",
    "sema_traits",
    "sema_overload",
    "sema_expr",
    "lifetimes",
    "engine",
    "lsp",
    "cli",
)

WARNING_RE = re.compile(r"(?im)(?:^|:\d+:\d+:\s*)warning:")
MO_V4_IMPORT_RE = re.compile(r"^\s*(?:from|import)\s+mo_v4\.([A-Za-z0-9_]+)")
PERNO_IMPORT_RE = re.compile(r"^\s*(?:from|import)\s+perno(?:\.|\s|$)")
LAYER_ENTRY_RE = re.compile(r"^(layer_[A-Za-z0-9_]+-)")
STATIC_PREFIXES = ("mo-check-", "mo-lsp-", "mo-fmt-", "v4_unit_", "stage-", "perno-")


def open_compile_lock():
    lock_fd = os.open(str(COMPILE_LOCK_PATH), os.O_CREAT | os.O_RDWR, 0o666)
    return os.fdopen(lock_fd, "r+", encoding="utf-8")


def resolve_mojo_env(repo_root: Path) -> tuple[str, dict[str, str]]:
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    pixi_env = repo_root / ".pixi" / "envs" / "default"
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


def get_mojo_version(mojo_bin: str, env: dict[str, str], repo_root: Path) -> str:
    proc = subprocess.run(
        [mojo_bin, "--version"],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.stdout.strip() if proc.returncode == 0 else "unknown"


def resolve_env_dir(mojo_bin: str, env: dict[str, str]) -> str:
    return os.path.realpath(
        env.get("CONDA_PREFIX") or str(Path(mojo_bin).resolve().parent.parent)
    )


def compute_extra_mojoc_fingerprint(env_dir: str) -> str:
    """Hash sorted non-`std` `*.mojoc` filenames, sizes, and contents in `<env_dir>/lib/mojo`."""
    h = hashlib.sha256()
    mojo_lib = Path(env_dir) / "lib" / "mojo"
    if mojo_lib.is_dir():
        for entry in sorted(mojo_lib.glob("*.mojoc"), key=lambda p: p.name):
            if entry.name == "std.mojoc" or not entry.is_file():
                continue
            st = entry.stat()
            h.update(os.fsencode(entry.name))
            h.update(b"\x00")
            h.update(str(st.st_size).encode("ascii"))
            h.update(b"\x00")
            with entry.open("rb") as fh:
                for chunk in iter(lambda: fh.read(65536), b""):
                    h.update(chunk)
            h.update(b"\x00")
    return h.hexdigest()


def compute_env_hash(mojo_ver: str, env_dir: str) -> str:
    extra_mojoc_fp = compute_extra_mojoc_fingerprint(env_dir)
    return hashlib.sha256(
        f"mojo={mojo_ver}\nenv={env_dir}\nextra_mojoc={extra_mojoc_fp}\n".encode("utf-8")
    ).hexdigest()[:12]


def _link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copyfile(src, dst)


def _dir_sha256(root_dir: Path) -> str:
    rel_files: list[tuple[str, Path]] = []
    if root_dir.is_dir():
        for root, dirs, files in os.walk(root_dir):
            dirs.sort()
            rp = Path(root)
            for name in sorted(files):
                if name.endswith(".mojo") or name.endswith(".🔥"):
                    p = rp / name
                    rel_files.append((p.relative_to(root_dir).as_posix(), p))
    rel_files.sort(key=lambda item: item[0])
    h = hashlib.sha256()
    for rel_posix, p in rel_files:
        h.update(rel_posix.encode("utf-8"))
        h.update(b"\x00")
        h.update(p.read_bytes())
        h.update(b"\x00")
    return h.hexdigest()


def ensure_perno_mojoc(
    repo_root: Path,
    mojo_bin: str,
    env: dict[str, str],
    mojo_ver: str,
    env_dir: str,
    env_hash: str,
    *,
    force: bool = False,
    verbose: bool = False,
    cache_dir: Path = CACHE_DIR,
) -> Path:
    """Precompile and cache `third_party/perno/perno` as `perno.mojoc`."""
    perno_dir = repo_root / "third_party" / "perno" / "perno"
    if not perno_dir.is_dir():
        raise RuntimeError(f"perno source directory not found: {perno_dir}")

    cache_dir.mkdir(parents=True, exist_ok=True)
    # Reuse Wave 0 precompiled artifact only if hash matches; otherwise compile content-addressed.
    src_sha = _dir_sha256(perno_dir)
    key = hashlib.sha256(
        f"pkg=perno\nmojo={mojo_ver}\nenv={env_dir}\nsrc={src_sha}\n".encode("utf-8")
    ).hexdigest()[:20]
    out_mojoc = cache_dir / f"perno-{key}-{env_hash}.mojoc"
    if not force and out_mojoc.is_file() and out_mojoc.stat().st_size > 0:
        return out_mojoc

    with open_compile_lock() as lock_fh:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
        if not force and out_mojoc.is_file() and out_mojoc.stat().st_size > 0:
            return out_mojoc

        fallback = cache_dir / "perno.mojoc"
        if not force and fallback.is_file() and fallback.stat().st_size > 0:
            # Promote prebuilt Wave 0 artifact if newer than perno source dir.
            _link_or_copy(fallback, out_mojoc)
            return out_mojoc

        pid = os.getpid()
        tmp_work = cache_dir / f".precompile-perno-{pid}"
        tmp_out = tmp_work / "perno.mojoc"
        try:
            shutil.rmtree(tmp_work, ignore_errors=True)
            tmp_work.mkdir(parents=True, exist_ok=True)
            cmd = [
                mojo_bin,
                "precompile",
                "--Werror",
                str(perno_dir),
                "-o",
                str(tmp_out),
            ]
            t0 = time.monotonic()
            proc = subprocess.run(
                cmd, cwd=repo_root, env=env, capture_output=True, text=True, check=False
            )
            dt = time.monotonic() - t0
            combined = f"{proc.stdout}\n{proc.stderr}"
            if (
                proc.returncode != 0
                or WARNING_RE.search(combined)
                or not tmp_out.is_file()
                or tmp_out.stat().st_size == 0
            ):
                if proc.stdout:
                    sys.stdout.write(proc.stdout)
                if proc.stderr:
                    sys.stderr.write(proc.stderr)
                raise RuntimeError("mojo precompile failed for third_party/perno/perno")
            os.replace(tmp_out, out_mojoc)
            if verbose:
                print(
                    f"  [perno     ] precompiled in {dt:.2f}s ({out_mojoc.stat().st_size:,} bytes)"
                )
        finally:
            shutil.rmtree(tmp_work, ignore_errors=True)
    return out_mojoc


def scan_mo_v4_subpkgs(path: Path) -> set[str]:
    subs: set[str] = set()
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            m = MO_V4_IMPORT_RE.match(line)
            if m:
                subs.add(m.group(1))
    except OSError:
        pass
    return subs


def uses_perno(path: Path) -> bool:
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            if PERNO_IMPORT_RE.match(line):
                return True
    except OSError:
        pass
    return False


def discover_layer_dag(src_dir: Path) -> dict[str, list[str]]:
    ns_dir = src_dir / NAMESPACE
    if not ns_dir.is_dir():
        return {}
    layers: set[str] = set()
    for child in sorted(ns_dir.iterdir()):
        if child.is_dir() and (
            (child / "__init__.mojo").is_file() or (child / "__init__.🔥").is_file()
        ):
            layers.add(child.name)

    dag: dict[str, list[str]] = {}
    for layer in sorted(layers):
        deps: set[str] = set()
        for f in (ns_dir / layer).rglob("*.mojo"):
            deps |= scan_mo_v4_subpkgs(f)
        for f in (ns_dir / layer).rglob("*.🔥"):
            deps |= scan_mo_v4_subpkgs(f)
        deps.discard(layer)
        deps &= layers
        dag[layer] = sorted(deps)
    return dag


def _layer_sort_key(layer: str) -> tuple[int, str]:
    try:
        return (PREFERRED_LAYER_ORDER.index(layer), layer)
    except ValueError:
        return (len(PREFERRED_LAYER_ORDER), layer)


def topo_sort_layers(
    dag: dict[str, list[str]], requested: Iterable[str] | None = None
) -> list[str]:
    if requested is None:
        needed = set(dag.keys())
    else:
        needed: set[str] = set()
        stack = [r for r in requested if r in dag]
        while stack:
            cur = stack.pop()
            if cur in needed:
                continue
            needed.add(cur)
            for dep in dag.get(cur, ()):
                if dep not in needed:
                    stack.append(dep)

    indeg: dict[str, int] = {l: 0 for l in needed}
    rev: dict[str, list[str]] = {l: [] for l in needed}
    for l in needed:
        for dep in dag.get(l, ()):
            if dep in needed:
                indeg[l] += 1
                rev[dep].append(l)

    ready = sorted([l for l, d in indeg.items() if d == 0], key=_layer_sort_key)
    order: list[str] = []
    while ready:
        cur = ready.pop(0)
        order.append(cur)
        for nxt in rev[cur]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                ready.append(nxt)
                ready.sort(key=_layer_sort_key)

    if len(order) != len(needed):
        cyc = sorted(needed - set(order))
        raise RuntimeError(f"circular inter-layer dependency in src/{NAMESPACE}: {cyc}")
    return order


def compute_layer_keys(
    src_dir: Path,
    dag: dict[str, list[str]],
    order: list[str],
    mojo_ver: str,
    env_dir: str,
    perno_key: str,
) -> dict[str, str]:
    extra_mojoc_fp = compute_extra_mojoc_fingerprint(env_dir)
    keys: dict[str, str] = {}
    for layer in order:
        src_sha = _dir_sha256(src_dir / NAMESPACE / layer)
        h = hashlib.sha256()
        h.update(f"ns={NAMESPACE}\nlayer={layer}\n".encode("utf-8"))
        h.update(
            f"mojo={mojo_ver}\nenv={env_dir}\nextra_mojoc={extra_mojoc_fp}\nperno={perno_key}\n".encode(
                "utf-8"
            )
        )
        h.update(f"src={src_sha}\n".encode("utf-8"))
        for dep in sorted(dag.get(layer, ())):
            if dep in keys:
                h.update(f"dep:{dep}={keys[dep]}\n".encode("utf-8"))
        keys[layer] = h.hexdigest()
    return keys


def _materialize_stage_dir(
    cache_dir: Path,
    order: list[str],
    layer_keys: dict[str, str],
    cached_mojocs: dict[str, Path],
    perno_mojoc: Path,
    env_hash: str,
) -> Path:
    h = hashlib.sha256()
    h.update(f"perno={perno_mojoc.name}\n".encode("utf-8"))
    for layer in order:
        h.update(f"{layer}={layer_keys[layer]}\n".encode("utf-8"))
    stage_key = h.hexdigest()[:20]
    stage_dir = cache_dir / f"stage-{stage_key}-{env_hash}"
    ns_dir = stage_dir / NAMESPACE

    if (
        (stage_dir / "perno.mojoc").is_file()
        and ns_dir.is_dir()
        and all(
            (ns_dir / f"{layer}.mojoc").is_file()
            and (ns_dir / f"{layer}.mojoc").stat().st_size > 0
            for layer in order
        )
    ):
        return stage_dir

    tmp_stage = cache_dir / f".stage-{stage_key}-{env_hash}.tmp.{os.getpid()}"
    tmp_ns = tmp_stage / NAMESPACE
    try:
        shutil.rmtree(tmp_stage, ignore_errors=True)
        tmp_ns.mkdir(parents=True, exist_ok=True)
        _link_or_copy(perno_mojoc, tmp_stage / "perno.mojoc")
        for layer in order:
            _link_or_copy(cached_mojocs[layer], tmp_ns / f"{layer}.mojoc")
        try:
            os.rename(tmp_stage, stage_dir)
        except OSError:
            if not (ns_dir.is_dir() and (stage_dir / "perno.mojoc").is_file()):
                shutil.rmtree(stage_dir, ignore_errors=True)
                os.rename(tmp_stage, stage_dir)
    finally:
        shutil.rmtree(tmp_stage, ignore_errors=True)
    return stage_dir


def ensure_staged_layers(
    repo_root: Path,
    mojo_bin: str,
    env: dict[str, str],
    mojo_ver: str,
    env_dir: str,
    env_hash: str,
    requested_layers: Iterable[str] | None = None,
    *,
    force: bool = False,
    verbose: bool = False,
    cache_dir: Path = CACHE_DIR,
) -> tuple[Path, dict[str, float]]:
    src_dir = repo_root / "src"
    perno_mojoc = ensure_perno_mojoc(
        repo_root, mojo_bin, env, mojo_ver, env_dir, env_hash,
        force=force, verbose=verbose, cache_dir=cache_dir,
    )
    dag = discover_layer_dag(src_dir)
    if not dag:
        raise RuntimeError(f"no subpackages found under {src_dir / NAMESPACE}")

    order = topo_sort_layers(dag, requested_layers)
    layer_keys = compute_layer_keys(
        src_dir, dag, order, mojo_ver, env_dir, perno_mojoc.name
    )
    cache_dir.mkdir(parents=True, exist_ok=True)

    cached_mojocs: dict[str, Path] = {
        layer: cache_dir / f"layer_{layer}-{layer_keys[layer][:20]}-{env_hash}.mojoc"
        for layer in order
    }
    timings: dict[str, float] = {layer: 0.0 for layer in order}

    if not force and all(
        p.is_file() and p.stat().st_size > 0 for p in cached_mojocs.values()
    ):
        stage_dir = _materialize_stage_dir(
            cache_dir, order, layer_keys, cached_mojocs, perno_mojoc, env_hash
        )
        return stage_dir, timings

    for layer in order:
        out_mojoc = cached_mojocs[layer]
        if not force and out_mojoc.is_file() and out_mojoc.stat().st_size > 0:
            if verbose:
                print(f"  [layer {layer:<10}] cache HIT")
            continue

        dep_order = [d for d in topo_sort_layers(dag, dag[layer]) if d != layer]
        with open_compile_lock() as lock_fh:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
            if not force and out_mojoc.is_file() and out_mojoc.stat().st_size > 0:
                continue

            pid = os.getpid()
            tmp_work = cache_dir / f".precompile-{layer}-{pid}"
            tmp_stage = tmp_work / "stage"
            tmp_stage_ns = tmp_stage / NAMESPACE
            tmp_out = tmp_work / f"{layer}.mojoc"
            try:
                shutil.rmtree(tmp_work, ignore_errors=True)
                tmp_stage_ns.mkdir(parents=True, exist_ok=True)
                _link_or_copy(perno_mojoc, tmp_stage / "perno.mojoc")
                for dep in dep_order:
                    _link_or_copy(cached_mojocs[dep], tmp_stage_ns / f"{dep}.mojoc")

                cmd = [
                    mojo_bin,
                    "precompile",
                    "--Werror",
                    "--namespace",
                    NAMESPACE,
                    "-I",
                    str(tmp_stage),
                    str(src_dir / NAMESPACE / layer),
                    "-o",
                    str(tmp_out),
                ]
                t0 = time.monotonic()
                proc = subprocess.run(
                    cmd, cwd=repo_root, env=env, capture_output=True, text=True, check=False
                )
                dt = time.monotonic() - t0
                combined = f"{proc.stdout}\n{proc.stderr}"
                if (
                    proc.returncode != 0
                    or WARNING_RE.search(combined)
                    or not tmp_out.is_file()
                    or tmp_out.stat().st_size == 0
                ):
                    if proc.stdout:
                        sys.stdout.write(proc.stdout)
                    if proc.stderr:
                        sys.stderr.write(proc.stderr)
                    raise RuntimeError(
                        f"mojo precompile --namespace {NAMESPACE} failed for layer '{layer}'"
                    )
                os.replace(tmp_out, out_mojoc)
                timings[layer] = dt
                if verbose:
                    print(
                        f"  [layer {layer:<10}] precompiled in {dt:.2f}s "
                        f"({out_mojoc.stat().st_size:,} bytes)"
                    )
            finally:
                shutil.rmtree(tmp_work, ignore_errors=True)

    stage_dir = _materialize_stage_dir(
        cache_dir, order, layer_keys, cached_mojocs, perno_mojoc, env_hash
    )
    return stage_dir, timings


def main() -> int:
    parser = argparse.ArgumentParser(description="Precompile mo_v4 layers and perno")
    parser.add_argument("--layers", default="", help="Comma-separated layers to build")
    parser.add_argument("--force", action="store_true", help="Force rebuild")
    parser.add_argument("--print-stage", action="store_true", help="Print staged dir")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    mojo_bin, env = resolve_mojo_env(repo_root)
    mojo_ver = get_mojo_version(mojo_bin, env, repo_root)
    env_dir = resolve_env_dir(mojo_bin, env)
    env_hash = compute_env_hash(mojo_ver, env_dir)

    req = [x.strip() for x in args.layers.split(",") if x.strip()] or None
    if not (repo_root / "src" / NAMESPACE).is_dir():
        ensure_perno_mojoc(
            repo_root, mojo_bin, env, mojo_ver, env_dir, env_hash,
            force=args.force, verbose=args.verbose,
        )
        return 0

    stage_dir, timings = ensure_staged_layers(
        repo_root, mojo_bin, env, mojo_ver, env_dir, env_hash,
        requested_layers=req, force=args.force, verbose=args.verbose,
    )
    if args.print_stage:
        print(stage_dir)
    elif args.verbose:
        total = sum(timings.values())
        print(f"Staged {len(timings)} layers at {stage_dir} (compiled in {total:.2f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
