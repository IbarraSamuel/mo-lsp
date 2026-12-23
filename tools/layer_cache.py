#!/usr/bin/env python3
"""Content-addressed per-layer `.mojoc` precompilation & staging for pure-namespace `mo_check`."""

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

NAMESPACE = "mo_check"
COMPILE_LOCK_PATH = Path("/tmp/mo_check_mojo_compile.lock")
BIN_CACHE_DIR = Path("/tmp/mo_check_bin_cache")
CACHE_MAX_BYTES = 768 * 1024 * 1024
CACHE_KEEP_PER_PREFIX = 6
CACHE_KEEP_PER_LAYER = 4

STATIC_CACHE_PREFIXES = (
    "mo-check-",
    "mo-lsp-",
    "unit_runner-",
    "unit_shard_",
    "unit_single_",
    "m2_loader_gate-",
    "parse_corpus-",
    "decode_mojoc_corpus-",
    "stage-",
    "pkg-",
)

PREFERRED_LAYER_ORDER = (
    "ir",
    "diag",
    "syntax",
    "mojoc",
    "vfs",
    "loader",
    "eval",
    "sema",
    "lifetimes",
    "index",
    "driver",
    "workspace",
    "query",
    "lsp",
    "cli",
)

WARNING_RE = re.compile(r"(?im)(?:^|:\d+:\d+:\s*)warning:")
MO_CHECK_IMPORT_RE = re.compile(r"^\s*(?:from|import)\s+mo_check\.([A-Za-z0-9_]+)")
LAYER_ENTRY_RE = re.compile(r"^(layer_[A-Za-z0-9_]+-)")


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


def compute_env_hash(mojo_ver: str, env_dir: str) -> str:
    return hashlib.sha256(
        f"mojo={mojo_ver}\nenv={env_dir}\n".encode("utf-8")
    ).hexdigest()[:12]


def _entry_size(path: Path, seen_inodes: set[tuple[int, int]]) -> int:
    try:
        if path.is_dir():
            total = 0
            for root, _dirs, files in os.walk(path):
                rp = Path(root)
                for fn in files:
                    fp = rp / fn
                    try:
                        st = fp.stat()
                        key = (st.st_dev, st.st_ino)
                        if key not in seen_inodes:
                            seen_inodes.add(key)
                            total += st.st_size
                    except OSError:
                        pass
            return total
        st = path.stat()
        key = (st.st_dev, st.st_ino)
        if key not in seen_inodes:
            seen_inodes.add(key)
            return st.st_size
        return 0
    except OSError:
        return 0


def _remove_cache_entry(path: Path) -> None:
    try:
        if path.is_dir():
            shutil.rmtree(path, ignore_errors=True)
        elif path.exists() or path.is_symlink():
            path.unlink()
    except OSError:
        pass
    meta = Path(f"{path}.meta")
    try:
        if meta.exists():
            meta.unlink()
    except OSError:
        pass


def _cache_group_and_limit(name: str) -> tuple[str, int]:
    m = LAYER_ENTRY_RE.match(name)
    if m:
        return m.group(1), CACHE_KEEP_PER_LAYER
    for pref in STATIC_CACHE_PREFIXES:
        if name.startswith(pref):
            return pref, CACHE_KEEP_PER_PREFIX
    return "", 0


def evict_bin_cache(
    cache_dir: Path,
    protect: set[Path],
    max_bytes: int = CACHE_MAX_BYTES,
) -> None:
    """Bounded per-group LRU eviction for /tmp/mo_check_bin_cache (call under compile lock)."""
    if not cache_dir.is_dir():
        return
    by_group: dict[str, tuple[int, list[tuple[float, int, Path]]]] = {}
    all_entries: list[tuple[float, int, Path]] = []
    seen_inodes: set[tuple[int, int]] = set()
    try:
        children = list(cache_dir.iterdir())
    except OSError:
        return

    # Sort entries newest-first before inode dedup so surviving entries hold byte accounting.
    dated: list[tuple[float, Path]] = []
    for entry in children:
        name = entry.name
        if (
            name.startswith(".")
            or name.endswith(".meta")
            or name.endswith(".json")
            or name.endswith(".lock")
        ):
            continue
        group, limit = _cache_group_and_limit(name)
        if not group:
            continue
        try:
            mtime = entry.stat().st_mtime
        except OSError:
            continue
        dated.append((mtime, entry))

    dated.sort(key=lambda r: r[0], reverse=True)
    for mtime, entry in dated:
        group, limit = _cache_group_and_limit(entry.name)
        sz = _entry_size(entry, seen_inodes)
        rec = (mtime, sz, entry)
        if group not in by_group:
            by_group[group] = (limit, [])
        by_group[group][1].append(rec)
        all_entries.append(rec)

    removed: set[Path] = set()
    for limit, items in by_group.values():
        items.sort(key=lambda r: r[0], reverse=True)
        for _mt, _sz, p in items[limit:]:
            if p not in protect:
                _remove_cache_entry(p)
                removed.add(p)

    remaining = [r for r in all_entries if r[2] not in removed]
    total_bytes = sum(r[1] for r in remaining)
    if total_bytes > max_bytes:
        remaining.sort(key=lambda r: r[0])  # oldest first
        for _mt, sz, p in remaining:
            if total_bytes <= max_bytes:
                break
            if p in protect:
                continue
            _remove_cache_entry(p)
            total_bytes -= sz


def scan_mo_check_subpkgs(path: Path) -> set[str]:
    subs: set[str] = set()
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            m = MO_CHECK_IMPORT_RE.match(line)
            if m:
                subs.add(m.group(1))
    except OSError:
        pass
    return subs


def discover_layer_dag(src_dir: Path) -> dict[str, list[str]]:
    """Discover all subpackages under src/mo_check/ and their direct inter-layer dependencies."""
    mc_dir = src_dir / NAMESPACE
    if not mc_dir.is_dir():
        return {}
    layers: set[str] = set()
    for child in sorted(mc_dir.iterdir()):
        if child.is_dir() and (
            (child / "__init__.mojo").is_file() or (child / "__init__.🔥").is_file()
        ):
            layers.add(child.name)

    dag: dict[str, list[str]] = {}
    for layer in sorted(layers):
        deps: set[str] = set()
        for f in (mc_dir / layer).rglob("*.mojo"):
            deps |= scan_mo_check_subpkgs(f)
        for f in (mc_dir / layer).rglob("*.🔥"):
            deps |= scan_mo_check_subpkgs(f)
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
    """Return topological build order for `requested` layers (or all layers if None)."""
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


def compute_layer_source_sha256(src_dir: Path, layer: str) -> str:
    layer_dir = src_dir / NAMESPACE / layer
    rel_files: list[tuple[str, Path]] = []
    if layer_dir.is_dir():
        for root, dirs, files in os.walk(layer_dir):
            dirs.sort()
            rp = Path(root)
            for name in sorted(files):
                if name.endswith(".mojo") or name.endswith(".🔥"):
                    p = rp / name
                    rel_files.append((p.relative_to(src_dir).as_posix(), p))
    rel_files.sort(key=lambda item: item[0])

    h = hashlib.sha256()
    for rel_posix, p in rel_files:
        h.update(rel_posix.encode("utf-8"))
        h.update(b"\x00")
        h.update(p.read_bytes())
        h.update(b"\x00")
    return h.hexdigest()


def compute_layer_keys(
    src_dir: Path,
    dag: dict[str, list[str]],
    order: list[str],
    mojo_ver: str,
    env_dir: str,
) -> dict[str, str]:
    """Compute transitive content-addressed SHA-256 keys for each layer in `order`."""
    keys: dict[str, str] = {}
    for layer in order:
        src_sha = compute_layer_source_sha256(src_dir, layer)
        h = hashlib.sha256()
        h.update(f"ns={NAMESPACE}\nlayer={layer}\n".encode("utf-8"))
        h.update(f"mojo={mojo_ver}\nenv={env_dir}\n".encode("utf-8"))
        h.update(f"src={src_sha}\n".encode("utf-8"))
        for dep in sorted(dag.get(layer, ())):
            if dep in keys:
                h.update(f"dep:{dep}={keys[dep]}\n".encode("utf-8"))
        keys[layer] = h.hexdigest()
    return keys


def _link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copyfile(src, dst)


def _materialize_stage_dir(
    cache_dir: Path,
    order: list[str],
    layer_keys: dict[str, str],
    cached_mojocs: dict[str, Path],
    env_hash: str,
    protect: set[Path],
) -> Path:
    h = hashlib.sha256()
    for layer in order:
        h.update(f"{layer}={layer_keys[layer]}\n".encode("utf-8"))
    stage_key = h.hexdigest()[:20]
    stage_dir = cache_dir / f"stage-{stage_key}-{env_hash}"
    ns_dir = stage_dir / NAMESPACE

    if ns_dir.is_dir() and all(
        (ns_dir / f"{layer}.mojoc").is_file()
        and (ns_dir / f"{layer}.mojoc").stat().st_size > 0
        for layer in order
    ):
        try:
            os.utime(stage_dir, None)
        except OSError:
            pass
        return stage_dir

    tmp_stage = cache_dir / f".stage-{stage_key}-{env_hash}.tmp.{os.getpid()}"
    tmp_ns = tmp_stage / NAMESPACE
    try:
        shutil.rmtree(tmp_stage, ignore_errors=True)
        tmp_ns.mkdir(parents=True, exist_ok=True)
        for layer in order:
            _link_or_copy(cached_mojocs[layer], tmp_ns / f"{layer}.mojoc")
        try:
            os.rename(tmp_stage, stage_dir)
        except OSError:
            if not (
                ns_dir.is_dir()
                and all((ns_dir / f"{l}.mojoc").is_file() for l in order)
            ):
                # Replace stale/partial stage dir cleanly under lock
                shutil.rmtree(stage_dir, ignore_errors=True)
                os.rename(tmp_stage, stage_dir)
        protect.add(stage_dir)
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
    cache_dir: Path = BIN_CACHE_DIR,
) -> tuple[Path, dict[str, float]]:
    """Ensure all transitive `.mojoc` layers are precompiled and staged under `<stage>/mo_check/`.

    Returns `(stage_dir, timings_by_layer)` where cached hits have timing `0.0`.
    """
    src_dir = repo_root / "src"
    dag = discover_layer_dag(src_dir)
    if not dag:
        raise RuntimeError(f"no subpackages found under {src_dir / NAMESPACE}")

    order = topo_sort_layers(dag, requested_layers)
    layer_keys = compute_layer_keys(src_dir, dag, order, mojo_ver, env_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    cached_mojocs: dict[str, Path] = {
        layer: cache_dir / f"layer_{layer}-{layer_keys[layer][:20]}-{env_hash}.mojoc"
        for layer in order
    }
    timings: dict[str, float] = {layer: 0.0 for layer in order}
    protect: set[Path] = set(cached_mojocs.values())

    # Fast lock-free check when all requested layers are already warm.
    if not force and all(
        p.is_file() and p.stat().st_size > 0 for p in cached_mojocs.values()
    ):
        for p in cached_mojocs.values():
            try:
                os.utime(p, None)
            except OSError:
                pass
        stage_dir = _materialize_stage_dir(
            cache_dir, order, layer_keys, cached_mojocs, env_hash, protect
        )
        return stage_dir, timings

    # Precompile missing layers in topological order, acquiring compile lock per layer.
    for layer in order:
        out_mojoc = cached_mojocs[layer]
        if not force and out_mojoc.is_file() and out_mojoc.stat().st_size > 0:
            try:
                os.utime(out_mojoc, None)
            except OSError:
                pass
            if verbose:
                print(f"  [layer {layer:<10}] cache HIT")
            continue

        # Collect transitive deps of this layer for isolated -I <dep_stage>
        dep_order = [d for d in topo_sort_layers(dag, dag[layer]) if d != layer]
        with open_compile_lock() as lock_fh:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
            if not force and out_mojoc.is_file() and out_mojoc.stat().st_size > 0:
                if verbose:
                    print(f"  [layer {layer:<10}] cache HIT (post-lock)")
                continue

            pid = os.getpid()
            tmp_work = cache_dir / f".precompile-{layer}-{pid}"
            tmp_stage_ns = tmp_work / "stage" / NAMESPACE
            # Output filename MUST be `<layer>.mojoc` so Mojo embeds the exact package name.
            tmp_out = tmp_work / f"{layer}.mojoc"
            try:
                shutil.rmtree(tmp_work, ignore_errors=True)
                tmp_stage_ns.mkdir(parents=True, exist_ok=True)
                for dep in dep_order:
                    _link_or_copy(cached_mojocs[dep], tmp_stage_ns / f"{dep}.mojoc")

                cmd = [
                    mojo_bin,
                    "precompile",
                    "--Werror",
                    "--namespace",
                    NAMESPACE,
                    "-I",
                    str(tmp_work / "stage"),
                    str(src_dir / NAMESPACE / layer),
                    "-o",
                    str(tmp_out),
                ]
                t0 = time.monotonic()
                proc = subprocess.run(
                    cmd,
                    cwd=repo_root,
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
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
                    sz = out_mojoc.stat().st_size
                    print(
                        f"  [layer {layer:<10}] precompiled in {dt:.2f}s ({sz:,} bytes)"
                    )
                evict_bin_cache(cache_dir, protect=protect)
            finally:
                shutil.rmtree(tmp_work, ignore_errors=True)
                try:
                    if tmp_out.exists():
                        tmp_out.unlink()
                except OSError:
                    pass

    stage_dir = _materialize_stage_dir(
        cache_dir, order, layer_keys, cached_mojocs, env_hash, protect
    )
    return stage_dir, timings


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Precompile and stage mo_check per-layer .mojoc packages."
    )
    parser.add_argument(
        "--layers",
        default="",
        help="Comma-separated target layers (default: all layers)",
    )
    parser.add_argument(
        "-f", "--force", action="store_true", help="Force re-precompile target layers"
    )
    parser.add_argument(
        "--print-stage",
        action="store_true",
        help="Print staged include root directory path",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Verbose timings")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    mojo_bin, env = resolve_mojo_env(repo_root)
    mojo_ver = get_mojo_version(mojo_bin, env, repo_root)
    env_dir = resolve_env_dir(mojo_bin, env)
    env_hash = compute_env_hash(mojo_ver, env_dir)

    requested = (
        [s.strip() for s in args.layers.split(",") if s.strip()]
        if args.layers
        else None
    )
    stage_dir, timings = ensure_staged_layers(
        repo_root=repo_root,
        mojo_bin=mojo_bin,
        env=env,
        mojo_ver=mojo_ver,
        env_dir=env_dir,
        env_hash=env_hash,
        requested_layers=requested,
        force=args.force,
        verbose=args.verbose,
    )
    if args.print_stage:
        print(stage_dir)
    elif args.verbose:
        rebuilt = sum(1 for dt in timings.values() if dt > 0.0)
        total = sum(timings.values())
        print(
            f"Staged {len(timings)} layers at {stage_dir} "
            f"({rebuilt} precompiled, {len(timings) - rebuilt} cached, {total:.2f}s)."
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
