#!/usr/bin/env python3
"""Differential audit comparing `mo_v4.fmt` against `mojo format` (`mblack`).

Copies corpus files into a temporary directory (never modifying repository files),
formats one copy with `mo_v4.fmt` (via `--formatter-cmd`, `./bin/mo-fmt`, or a
temporary `-O3 --Werror` driver compiled against cached v4 layers) and another
copy with `mojo format -q --line-length <N>`, then reports exact-match rate,
whitespace-only match rate, latencies, and categorized top divergences.
"""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import collections
import difflib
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

from v4_layer_cache import (
    WARNING_RE,
    compute_env_hash,
    ensure_staged_layers,
    get_mojo_version,
    resolve_env_dir,
    resolve_mojo_env,
)

DRIVER_SRC = r"""
from std.collections import List
from std.sys import argv
from std.time import perf_counter_ns
from mo_v4.fmt import FormatOptions, format_source


def _read_file(path: String) raises -> String:
    with open(path, "r") as fh:
        return String(from_utf8=fh.read_bytes())


def _write_file(path: String, data: String) raises:
    with open(path, "w") as fh:
        fh.write_bytes(data.as_bytes())


def main() raises:
    var args = argv()
    if len(args) < 3:
        raise Error("usage: fmt_driver <line_length> <manifest_path>")
    var ll = Int(String(args[1]))
    var manifest = _read_file(String(args[2]))
    var opts = FormatOptions(line_length=ll)
    var bs = manifest.as_bytes()
    var pos = 0
    var total_ns: UInt64 = 0
    var fails = 0
    while pos < len(bs):
        var nl = pos
        while nl < len(bs) and bs[nl] != UInt8(ord("\n")):
            nl += 1
        if nl == pos:
            pos = nl + 1
            continue
        var line = String(StringSpan(unsafe_from_utf8=bs[pos:nl]))
        pos = nl + 1
        var lbs = line.as_bytes()
        var tab = -1
        for k in range(len(lbs)):
            if lbs[k] == UInt8(ord("\t")):
                tab = k
                break
        if tab < 0:
            raise Error("bad manifest line: " + line)
        var src_path = String(StringSpan(unsafe_from_utf8=lbs[0:tab]))
        var dst_path = String(StringSpan(unsafe_from_utf8=lbs[tab + 1 : len(lbs)]))
        var src = _read_file(src_path)
        var t0 = perf_counter_ns()
        var res = format_source(src, opts)
        var dt = UInt64(perf_counter_ns() - t0)
        total_ns += dt
        if not res.ok:
            fails += 1
            print("ERR\t" + src_path + "\t" + String(res.error_kind) + "\t" + res.error)
            _write_file(dst_path, src)
        else:
            _write_file(dst_path, res.text)
    print("TOTAL_MS\t" + String(Float64(total_ns) / 1_000_000.0))
    if fails > 0:
        raise Error("formatter failed on " + String(fails) + " files")
"""


def _read_text(path: Path) -> str:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return fh.read()


def collect_mojo_files(repo_root: Path, dirs: list[str]) -> list[Path]:
    files: list[Path] = []
    seen: set[Path] = set()
    for d in dirs:
        root = (repo_root / d).resolve()
        if not root.exists():
            raise FileNotFoundError(f"path does not exist: {d}")
        if root.is_file():
            if root.suffix != ".mojo":
                raise ValueError(f"not a .mojo file: {d}")
            if root not in seen:
                seen.add(root)
                files.append(root)
        elif root.is_dir():
            for p in sorted(root.rglob("*.mojo")):
                rp = p.resolve()
                if rp not in seen:
                    seen.add(rp)
                    files.append(rp)
        else:
            raise ValueError(f"unsupported path: {d}")
    return files


def compile_temp_driver(repo_root: Path, tmp_dir: Path) -> tuple[Path, str, dict[str, str]]:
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
        force=False,
        verbose=False,
    )
    driver_mojo = tmp_dir / "fmt_driver.mojo"
    driver_bin = tmp_dir / "fmt_driver"
    driver_mojo.write_text(DRIVER_SRC, encoding="utf-8")
    cmd = [
        mojo_bin,
        "build",
        "-O3",
        "--Werror",
        "-j",
        "4",
        "-I",
        str(stage_dir),
        str(driver_mojo),
        "-o",
        str(driver_bin),
    ]
    proc = subprocess.run(cmd, cwd=repo_root, env=env, capture_output=True, text=True, check=False)
    if proc.returncode != 0 or WARNING_RE.search(f"{proc.stdout}\n{proc.stderr}"):
        sys.stderr.write(proc.stdout + proc.stderr)
        raise RuntimeError(f"failed to compile temporary fmt driver (rc={proc.returncode})")
    return driver_bin, mojo_bin, env


def _strip_ws_lines(text: str) -> str:
    return "\n".join(line.strip() for line in text.splitlines() if line.strip())


def _categorize_hunk(removed: list[str], added: list[str]) -> str:
    rem_s = "\n".join(removed)
    add_s = "\n".join(added)
    rem_nb = [x for x in removed if x.strip()]
    add_nb = [x for x in added if x.strip()]

    if not rem_nb and not add_nb:
        return "blank_lines"
    if len(rem_nb) == len(add_nb) and all(
        a.strip() == b.strip() for a, b in zip(rem_nb, add_nb)
    ):
        return "indent_or_trailing_ws"
    if "#" in rem_s or "#" in add_s:
        rem_nc = [re.sub(r"#.*$", "", x).strip() for x in rem_nb]
        add_nc = [re.sub(r"#.*$", "", x).strip() for x in add_nb]
        if rem_nc == add_nc:
            return "comment_spacing_or_placement"
    if re.sub(r"['\"]", '"', rem_s) == re.sub(r"['\"]", '"', add_s):
        return "quote_style"
    if re.sub(r",\s*", "", rem_s) == re.sub(r",\s*", "", add_s):
        return "trailing_comma_or_comma_wrap"
    rem_compact = re.sub(r"\s+", "", rem_s)
    add_compact = re.sub(r"\s+", "", add_s)
    if rem_compact == add_compact:
        if any(len(x) > 80 for x in rem_nb + add_nb):
            return "line_wrap_over_80"
        return "line_wrap_or_spacing"
    if rem_compact.replace("(", "").replace(")", "") == add_compact.replace("(", "").replace(")", ""):
        return "parens_wrap_or_redundant"
    if ("import " in rem_s or "from " in rem_s) and ("import " in add_s or "from " in add_s):
        return "import_layout"
    if ("def " in rem_s or "struct " in rem_s or "trait " in rem_s or "comptime " in rem_s) and (
        "def " in add_s or "struct " in add_s or "trait " in add_s or "comptime " in add_s
    ):
        return "decl_header_wrap"
    if (rem_s.count('"') + rem_s.count("'")) != (add_s.count('"') + add_s.count("'")):
        return "string_concat_or_wrap"
    return "other_layout"


def analyze_diff(
    rel: str,
    mojo_text: str,
    ours_text: str,
    cat_counts: collections.Counter[str],
    cat_samples: dict[str, list[str]],
    max_samples: int,
) -> tuple[bool, bool, int]:
    if mojo_text == ours_text:
        return True, True, 0
    ws_eq = _strip_ws_lines(mojo_text) == _strip_ws_lines(ours_text)
    m_lines = mojo_text.splitlines()
    o_lines = ours_text.splitlines()
    sm = difflib.SequenceMatcher(a=m_lines, b=o_lines, autojunk=False)
    diff_hunks = 0
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        diff_hunks += 1
        rem = m_lines[i1:i2]
        add = o_lines[j1:j2]
        cat = _categorize_hunk(rem, add)
        cat_counts[cat] += 1
        samples = cat_samples.setdefault(cat, [])
        if len(samples) < max_samples:
            snippet_m = " | ".join(rem[:4])
            snippet_o = " | ".join(add[:4])
            if len(rem) > 4:
                snippet_m += f" | ...(+{len(rem)-4})"
            if len(add) > 4:
                snippet_o += f" | ...(+{len(add)-4})"
            samples.append(f"  {rel}:{i1+1}\n    mojo: {snippet_m}\n    ours: {snippet_o}")
    return False, ws_eq, diff_hunks


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare mo_v4.fmt against mojo format")
    parser.add_argument(
        "--dirs",
        nargs="+",
        default=["src/mo_v4"],
        help="Directories or .mojo files relative to repo root (default: src/mo_v4)",
    )
    parser.add_argument(
        "--line-length",
        "-l",
        type=int,
        default=80,
        help="Line length passed to both formatters (default: 80)",
    )
    parser.add_argument(
        "--formatter-cmd",
        type=str,
        default="",
        help="Optional path to mo-fmt binary; defaults to ./bin/mo-fmt if present, else temp driver",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=4,
        help="Max sample hunks per divergence category (default: 4)",
    )
    parser.add_argument(
        "--show-files",
        type=int,
        default=15,
        help="Show top N files with most differing hunks (default: 15)",
    )
    parser.add_argument(
        "--no-bench-check-body",
        action="store_true",
        help="Skip standalone single-file check_body.mojo mojo-format timing comparison",
    )
    args = parser.parse_args()
    if args.line_length <= 0:
        parser.error("--line-length must be > 0")

    repo_root = TOOLS_DIR.parent
    try:
        files = collect_mojo_files(repo_root, args.dirs)
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if not files:
        print("No .mojo files found.", file=sys.stderr)
        return 1

    with tempfile.TemporaryDirectory(prefix="mo_fmt_diff.") as tmp_str:
        tmp_dir = Path(tmp_str)
        ours_dir = tmp_dir / "ours"
        mojo_dir = tmp_dir / "mojo"
        ours_dir.mkdir()
        mojo_dir.mkdir()

        manifest_lines: list[str] = []
        mojo_targets: list[Path] = []
        rel_map: list[tuple[str, Path, Path]] = []
        m_dst_by_str: dict[str, str] = {}
        m_dst_by_resolved: dict[Path, str] = {}

        for idx, src in enumerate(files):
            try:
                rel = str(src.relative_to(repo_root))
            except ValueError:
                rel = str(src)
            m_dst = mojo_dir / f"{idx:04d}.mojo"
            o_dst = ours_dir / f"{idx:04d}.mojo"
            shutil.copy2(src, m_dst)
            mojo_targets.append(m_dst)
            m_dst_by_str[str(m_dst)] = rel
            m_dst_by_resolved[m_dst.resolve()] = rel
            manifest_lines.append(f"{src}\t{o_dst}")
            rel_map.append((rel, m_dst, o_dst))

        formatter_cmd = args.formatter_cmd.strip()
        if not formatter_cmd and (repo_root / "bin" / "mo-fmt").is_file():
            formatter_cmd = str(repo_root / "bin" / "mo-fmt")

        in_mem_ms: float | None = None
        if formatter_cmd:
            mojo_bin, env = resolve_mojo_env(repo_root)
            for src, (_, _, o_dst) in zip(files, rel_map):
                shutil.copy2(src, o_dst)
            t0 = time.perf_counter()
            proc = subprocess.run(
                [formatter_cmd, "-l", str(args.line_length), str(ours_dir)],
                cwd=repo_root,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            ours_ms = (time.perf_counter() - t0) * 1000.0
            if proc.returncode != 0:
                sys.stderr.write(proc.stdout + proc.stderr)
                return proc.returncode or 1
        else:
            driver_bin, mojo_bin, env = compile_temp_driver(repo_root, tmp_dir)
            manifest = tmp_dir / "manifest.tsv"
            manifest.write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")
            t0 = time.perf_counter()
            proc = subprocess.run(
                [str(driver_bin), str(args.line_length), str(manifest)],
                cwd=repo_root,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            ours_ms = (time.perf_counter() - t0) * 1000.0
            if proc.returncode != 0:
                sys.stderr.write(proc.stdout + proc.stderr)
                return proc.returncode or 1
            for line in proc.stdout.splitlines():
                if line.startswith("TOTAL_MS\t"):
                    in_mem_ms = float(line.split("\t", 1)[1])

        t1 = time.perf_counter()
        proc_m = subprocess.run(
            [mojo_bin, "format", "-q", "--line-length", str(args.line_length)]
            + [str(p) for p in mojo_targets],
            cwd=repo_root,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        mojo_ms = (time.perf_counter() - t1) * 1000.0

        mojo_failed_rels: set[str] = set()
        for raw_p in re.findall(r"^error: cannot format (.+?):", proc_m.stderr, re.M):
            rel_hit = m_dst_by_str.get(raw_p)
            if rel_hit is None:
                cand = Path(raw_p)
                rel_hit = m_dst_by_resolved.get(cand.resolve())
                if rel_hit is None and not cand.is_absolute():
                    rel_hit = m_dst_by_resolved.get((repo_root / cand).resolve())
            if rel_hit is not None:
                mojo_failed_rels.add(rel_hit)
            else:
                print(
                    f"warning: could not map mojo format error path: {raw_p}",
                    file=sys.stderr,
                )

        if proc_m.returncode != 0:
            if not mojo_failed_rels:
                sys.stderr.write(proc_m.stdout + proc_m.stderr)
                print(
                    f"error: mojo format exited with {proc_m.returncode} and zero error paths matched stderr",
                    file=sys.stderr,
                )
                return proc_m.returncode or 1

        exact = 0
        ws_only = 0
        total_hunks = 0
        cat_counts: collections.Counter[str] = collections.Counter()
        cat_samples: dict[str, list[str]] = {}
        file_hunks: list[tuple[int, str]] = []
        orig_exact_vs_mojo = 0
        orig_exact_vs_ours = 0

        for src, (rel, m_dst, o_dst) in zip(files, rel_map):
            orig_t = _read_text(src)
            o_t = _read_text(o_dst)
            if orig_t == o_t:
                orig_exact_vs_ours += 1
            if rel in mojo_failed_rels:
                continue
            m_t = _read_text(m_dst)
            if orig_t == m_t:
                orig_exact_vs_mojo += 1
            is_eq, is_ws, hunks = analyze_diff(
                rel, m_t, o_t, cat_counts, cat_samples, args.samples
            )
            if is_eq:
                exact += 1
                ws_only += 1
            else:
                if is_ws:
                    ws_only += 1
                total_hunks += hunks
                file_hunks.append((hunks, rel))

        def _fmt_pct(num: int, den: int) -> str:
            if den <= 0:
                return f"{num}/{den} (n/a)"
            return f"{num}/{den} ({100.0 * num / den:.1f}%)"

        n = len(files)
        mojo_errs = len(mojo_failed_rels)
        compared = n - mojo_errs
        print(f"=== mo_v4.fmt vs mojo format (line_length={args.line_length}) ===")
        print(f"Dirs: {', '.join(args.dirs)}")
        print(f"Files: {n} (compared: {compared}, mojo format parse errors: {mojo_errs}/{n})")
        for bad_rel in sorted(mojo_failed_rels):
            print(f"  excluded (mojo format parse error): {bad_rel}")
        print(f"Orig already matches mojo format: {_fmt_pct(orig_exact_vs_mojo, compared)}")
        print(f"Orig already matches mo_v4.fmt:   {_fmt_pct(orig_exact_vs_ours, n)}")
        print(f"Exact match (ours == mojo):       {_fmt_pct(exact, compared)}")
        print(f"Token/non-ws match:               {_fmt_pct(ws_only, compared)}")
        print(f"Total differing hunks:            {total_hunks}")
        speedup = (mojo_ms / ours_ms) if ours_ms > 0 else 0.0
        extra = (
            f" [driver in-memory: {in_mem_ms:.1f} ms]"
            if in_mem_ms is not None
            else ""
        )
        print(
            f"Latency (wall): mo_v4.fmt={ours_ms:.1f} ms vs mojo format={mojo_ms:.1f} ms ({speedup:.1f}x faster){extra}"
        )

        print("\nTop divergence categories (by hunk count):")
        for cat, cnt in cat_counts.most_common():
            print(f"  {cat}: {cnt}")
            for sample in cat_samples.get(cat, []):
                print(sample)

        if file_hunks and args.show_files > 0:
            print(f"\nTop {min(args.show_files, len(file_hunks))} files by differing hunks:")
            for hunks, rel in sorted(file_hunks, reverse=True)[: args.show_files]:
                print(f"  {hunks:4d}  {rel}")

        if not args.no_bench_check_body:
            cb = repo_root / "src/mo_v4/sema_expr/check_body.mojo"
            if cb.is_file():
                cb_copy = tmp_dir / "check_body_bench.mojo"
                shutil.copy2(cb, cb_copy)
                t_cb0 = time.perf_counter()
                proc_cb = subprocess.run(
                    [mojo_bin, "format", "-q", "--line-length", str(args.line_length), str(cb_copy)],
                    cwd=repo_root,
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                cb_ms = (time.perf_counter() - t_cb0) * 1000.0
                if proc_cb.returncode == 0:
                    print(f"\nSingle-file check_body.mojo mojo format: {cb_ms:.1f} ms")
                else:
                    print(f"\nSingle-file check_body.mojo mojo format failed rc={proc_cb.returncode}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
