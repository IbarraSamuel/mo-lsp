#!/usr/bin/env python3
"""Deterministic seeded grammar & robustness fuzzer for `mo_v4` CST and `mo-check-v4`.

Mutates real Mojo source files from:
- `src/mo_v4/`
- `/home/antigravity/deps/modular/Mojo/stdlib/std/builtin/`
- `/home/antigravity/deps/modular/Mojo/test/mojo-parser/`

Mutation operators:
- random insertions (keywords, tokens, operators, indentation, newlines)
- random deletions (byte/line/token slices)
- truncations (including mid-line, mid-string, mid-UTF-8)
- token swaps
- unbalanced brackets/quotes (`(`, `)`, `[`, `]`, `{`, `}`, `"`, `'`, `\"\"\"`, `'''`)
- deep nesting (parens, brackets, braces, nested `if True:`, generic `A[B[...]]`)
- unicode and control bytes (emoji, RTL, NUL, C0 controls, CRLF/CR, invalid UTF-8)

Checks:
1. `bin/mo-check-v4 --output-format json` on every mutated input with strict
   per-input timeout (default 5.0s): asserts 0 crashes (exit code 0 or 1 only,
   no SIGSEGV/SIGABRT), 0 hangs, and valid JSON stdout.
2. CST lossless byte-for-byte round-trip (`render_bytes_eq`) in `PARSE_FULL`,
   `PARSE_LAZY_DECL`, and `PARSE_TOP_SKIP` on valid-UTF-8 mutated inputs via a
   temporary compiled `mo_v4.syntax` harness (enabled by default in full mode
   or with `--with-cst`; skipped in `--smoke` to keep CI fast). Optionally runs
   `tests/v4/integration/test_cst_corpus.mojo` when `--run-cst-corpus` is set.
"""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import fcntl
import json
import os
import pathlib
import random
import re
import subprocess
import tempfile
import time
from typing import Any


REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
MODULAR_DIR = pathlib.Path(os.environ.get("MO_V4_MODULAR_DIR", "/home/antigravity/deps/modular"))
TOOLS_DIR = REPO_ROOT / "tools"


# ---------------------------------------------------------------------------
# Deterministic Mutation Operators
# ---------------------------------------------------------------------------

INSERT_TOKENS: tuple[bytes, ...] = (
    b"def ",
    b"struct ",
    b"trait ",
    b"comptime ",
    b"alias ",
    b"var ",
    b"ref ",
    b"mut ",
    b"owned ",
    b"deinit ",
    b"raises ",
    b"match ",
    b"case ",
    b"if True:\n    pass\n",
    b"for i in range(1):\n",
    b"while True:\n    break\n",
    b"return ",
    b"try:\n    pass\nexcept:\n    pass\nfinally:\n    pass\n",
    b"@implicit\n",
    b"->",
    b":=",
    b"::",
    b"...",
    b"^",
    b":\n",
    b"\n    ",
    b"\t",
    b"__mlir_op.",
    b"foo(bar)",
    b"List[Int]",
    b"Optional[String]",
    b"Origin[mut=True]",
    b"__accesses(",
    b"# fuzz comment\n",
)

UNBALANCED_SNIPPETS: tuple[bytes, ...] = (
    b"(",
    b")",
    b"(((",
    b")))",
    b"[",
    b"]",
    b"[[[",
    b"]]]",
    b"{",
    b"}",
    b'"',
    b"'",
    b'"""',
    b"'''",
    b'r"',
    b'r"""',
    b'b"',
    b"`",
    b"([{\"'",
    b"'''\nunterminated",
    b'"""\nunterminated',
    b"\\",
    b"\\\n",
)

UNICODE_AND_CONTROL: tuple[bytes, ...] = (
    b"\x00",
    b"\x00\x00",
    b"\x01\x02\x07\x08\x0b\x0c\x0e\x1b\x1f",
    b"\x7f",
    b"\r",
    b"\r\n",
    b"\r\r\n",
    b"\xef\xbb\xbf",  # UTF-8 BOM
    "🔥".encode("utf-8"),
    "café_αβγ_日本語".encode("utf-8"),
    "\u200b\u202e\u2066".encode("utf-8"),  # zero-width + bidi controls
    b"\xff",
    b"\xfe\xff",
    b"\x80\x80",
    b"\xc0\xaf",  # overlong UTF-8
    b"\xed\xa0\x80",  # UTF-8 surrogate
)

TOKEN_RE = re.compile(rb"[A-Za-z_][A-Za-z0-9_]*|[0-9]+|\s+|[^\sA-Za-z0-9_]")


def mut_insert(data: bytes, rng: random.Random) -> bytes:
    pos = rng.randint(0, len(data))
    tok = rng.choice(INSERT_TOKENS)
    return data[:pos] + tok + data[pos:]


def mut_delete(data: bytes, rng: random.Random) -> bytes:
    if not data:
        return data
    mode = rng.randrange(3)
    if mode == 0:
        # Delete byte slice
        start = rng.randrange(len(data))
        span = rng.randint(1, min(len(data) - start, 64))
        return data[:start] + data[start + span :]
    elif mode == 1:
        # Delete a whole line
        lines = data.splitlines(keepends=True)
        if not lines:
            return data
        idx = rng.randrange(len(lines))
        del lines[idx]
        return b"".join(lines)
    else:
        # Delete a token
        toks = TOKEN_RE.findall(data)
        if not toks:
            return data
        del toks[rng.randrange(len(toks))]
        return b"".join(toks)


def mut_truncate(data: bytes, rng: random.Random) -> bytes:
    if not data:
        return data
    cut = rng.randint(0, len(data) - 1)
    return data[:cut]


def mut_swap_tokens(data: bytes, rng: random.Random) -> bytes:
    toks = TOKEN_RE.findall(data)
    if len(toks) < 2:
        return data
    i = rng.randrange(len(toks))
    j = rng.randrange(len(toks))
    if i == j:
        j = (j + 1) % len(toks)
    toks[i], toks[j] = toks[j], toks[i]
    return b"".join(toks)


def mut_unbalanced(data: bytes, rng: random.Random) -> bytes:
    out = data
    for _ in range(rng.randint(1, 3)):
        pos = rng.randint(0, len(out))
        out = out[:pos] + rng.choice(UNBALANCED_SNIPPETS) + out[pos:]
    return out


def mut_deep_nesting(data: bytes, rng: random.Random) -> bytes:
    style = rng.randrange(4)
    depth = rng.choice((40, 120, 350, 1050))
    if style == 0:
        payload = (b"(" * depth) + b"x" + (b")" * depth) + b"\n"
    elif style == 1:
        payload = (b"[" * depth) + b"0" + (b"]" * depth) + b"\n"
    elif style == 2:
        payload = b"var _n: " + (b"List[" * min(depth, 300)) + b"Int" + (b"]" * min(depth, 300)) + b"\n"
    else:
        blk_depth = min(depth, 120)
        lines = [b"def _deep():\n"]
        for d in range(blk_depth):
            lines.append((b"  " * (d + 1)) + b"if True:\n")
        lines.append((b"  " * (blk_depth + 1)) + b"pass\n")
        payload = b"".join(lines)
    pos = rng.randint(0, len(data)) if data else 0
    return data[:pos] + b"\n" + payload + data[pos:]


def mut_unicode_control(data: bytes, rng: random.Random) -> bytes:
    out = data
    for _ in range(rng.randint(1, 3)):
        pos = rng.randint(0, len(out))
        out = out[:pos] + rng.choice(UNICODE_AND_CONTROL) + out[pos:]
    return out


MUTATORS = (
    ("insert", mut_insert),
    ("delete", mut_delete),
    ("truncate", mut_truncate),
    ("swap_tokens", mut_swap_tokens),
    ("unbalanced", mut_unbalanced),
    ("deep_nesting", mut_deep_nesting),
    ("unicode_control", mut_unicode_control),
)

EDGE_CASES: list[tuple[str, bytes]] = [
    ("edge_empty", b""),
    ("edge_single_nul", b"\x00"),
    ("edge_whitespace_cr", b" \t\r\n\r\t   \x0c"),
    ("edge_invalid_utf8", b"def foo():\n    return \xff\xfe\x80\xc0\xaf\n"),
    ("edge_deep_parens_1200", b"var x = " + b"(" * 1200 + b"1" + b")" * 1200 + b"\n"),
    ("edge_unclosed_triple_quote", b'def f():\n    var s = """\x00' + "🔥".encode("utf-8") + b"\r\n"),
    ("edge_bom_ctrl_match", b"\xef\xbb\xbfmatch :\n\x01case\x7f:\n"),
]


# ---------------------------------------------------------------------------
# Corpus Collection
# ---------------------------------------------------------------------------


def collect_seed_corpus(max_file_bytes: int = 40_000) -> list[tuple[str, pathlib.Path]]:
    roots = [
        ("mo_v4", REPO_ROOT / "src" / "mo_v4"),
        ("stdlib_builtin", MODULAR_DIR / "Mojo" / "stdlib" / "std" / "builtin"),
        ("mojo_parser", MODULAR_DIR / "Mojo" / "test" / "mojo-parser"),
    ]
    out: list[tuple[str, pathlib.Path]] = []
    for label, root in roots:
        if not root.is_dir():
            continue
        for p in sorted(root.rglob("*.mojo")):
            try:
                sz = p.stat().st_size
            except OSError:
                continue
            if 0 < sz <= max_file_bytes:
                out.append((f"{label}:{p.relative_to(root).as_posix()}", p))
    return out


# ---------------------------------------------------------------------------
# Temporary CST Round-Trip Harness (uses cached mo_v4.syntax layer)
# ---------------------------------------------------------------------------

CST_HARNESS_SRC = r'''"""Temporary CST round-trip verifier for fuzzed valid-UTF-8 Mojo inputs."""

from std.collections import List
from std.os import listdir
from std.sys import argv

from mo_v4.syntax import PARSE_FULL, PARSE_LAZY_DECL, PARSE_TOP_SKIP, parse_source


def _read_bytes(path: String) raises -> List[UInt8]:
    with open(path, "r") as fh:
        return fh.read_bytes()


def main() raises:
    var args = argv()
    if len(args) < 2:
        raise Error("usage: cst_fuzz_harness <dir>")
    var target = String(args[1])
    var entries = listdir(target)
    sort(entries)
    var checked = 0
    var failed = 0
    for i in range(len(entries)):
        var name = entries[i]
        if not name.endswith(".mojo"):
            continue
        var full = target + "/" + name
        var raw = _read_bytes(full)
        var src = String(from_utf8=raw)
        var tf = parse_source(src, PARSE_FULL)
        if not tf.render_bytes_eq(src):
            print("CST_MISMATCH FULL " + name)
            failed += 1
        var tl = parse_source(src, PARSE_LAZY_DECL)
        if not tl.render_bytes_eq(src):
            print("CST_MISMATCH LAZY " + name)
            failed += 1
        var tt = parse_source(src, PARSE_TOP_SKIP)
        if not tt.render_bytes_eq(src):
            print("CST_MISMATCH TOP " + name)
            failed += 1
        checked += 1
    print("CST_SUMMARY checked=" + String(checked) + " failed=" + String(failed))
    if failed > 0:
        raise Error("CST round-trip failures detected")
'''


def build_cst_harness(td_path: pathlib.Path) -> tuple[pathlib.Path | None, str]:
    if str(TOOLS_DIR) not in sys.path:
        sys.path.insert(0, str(TOOLS_DIR))
    try:
        from v4_layer_cache import (
            WARNING_RE,
            compute_env_hash,
            ensure_staged_layers,
            get_mojo_version,
            open_compile_lock,
            resolve_env_dir,
            resolve_mojo_env,
        )
    except Exception as exc:
        return (None, f"failed to import v4_layer_cache: {exc}")

    mojo_bin, env = resolve_mojo_env(REPO_ROOT)
    mojo_ver = get_mojo_version(mojo_bin, env, REPO_ROOT)
    env_dir = resolve_env_dir(mojo_bin, env)
    env_hash = compute_env_hash(mojo_ver, env_dir)
    stage_dir, _ = ensure_staged_layers(
        REPO_ROOT,
        mojo_bin,
        env,
        mojo_ver,
        env_dir,
        env_hash,
        requested_layers=["base", "syntax"],
        force=False,
        verbose=False,
    )
    src_path = td_path / "cst_fuzz_harness.mojo"
    out_bin = td_path / "cst_fuzz_harness"
    src_path.write_text(CST_HARNESS_SRC, encoding="utf-8")
    with open_compile_lock() as lock_fh:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
        proc = subprocess.run(
            [
                mojo_bin,
                "build",
                "-O2",
                "--Werror",
                "-j",
                "4",
                "-I",
                str(stage_dir),
                str(src_path),
                "-o",
                str(out_bin),
            ],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
    if proc.returncode != 0 or WARNING_RE.search(f"{proc.stdout}\n{proc.stderr}"):
        return (None, f"CST harness build failed (rc={proc.returncode}): {proc.stderr[-600:]}")
    return (out_bin, "")


# ---------------------------------------------------------------------------
# Main Fuzzer Loop
# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Deterministic seeded grammar & crash fuzzer for mo-check-v4 and mo_v4.syntax"
    )
    parser.add_argument("--seed", type=int, default=1337, help="Deterministic RNG seed")
    parser.add_argument(
        "--steps",
        type=int,
        default=0,
        help="Total mutated inputs to fuzz (default: 40 in --smoke, 250 otherwise)",
    )
    parser.add_argument("--smoke", action="store_true", help="Fast CI smoke mode")
    parser.add_argument("--timeout", type=float, default=5.0, help="Per-input timeout in seconds")
    parser.add_argument("--check-bin", default="bin/mo-check-v4", help="Path to mo-check-v4 binary")
    parser.add_argument("--cache-dir", default="", help="Override BaseImage cache directory")
    parser.add_argument(
        "--with-cst",
        action="store_true",
        help="Force compiling & running temp CST 3-mode round-trip harness even in --smoke",
    )
    parser.add_argument(
        "--skip-cst",
        action="store_true",
        help="Skip temp CST 3-mode round-trip harness",
    )
    parser.add_argument(
        "--run-cst-corpus",
        action="store_true",
        help="Also build & run tests/v4/integration/test_cst_corpus.mojo",
    )
    parser.add_argument("--json-out", default="", help="Optional path to write JSON report")
    parser.add_argument("--max-failures", type=int, default=10, help="Max failures printed in detail")
    args = parser.parse_args()

    t0 = time.monotonic()
    rng = random.Random(args.seed)
    target_steps = args.steps if args.steps > 0 else (40 if args.smoke else 250)
    run_cst = (args.with_cst or not args.smoke) and not args.skip_cst

    check_bin = (
        (REPO_ROOT / args.check_bin).resolve()
        if not pathlib.Path(args.check_bin).is_absolute()
        else pathlib.Path(args.check_bin)
    )
    if not check_bin.is_file():
        print(f"ERROR: checker binary not found: {check_bin}", file=sys.stderr)
        return 2

    corpus = collect_seed_corpus()
    if not corpus:
        print("ERROR: no seed Mojo files found", file=sys.stderr)
        return 2

    print(
        f"[grammar-fuzz] seed={args.seed} smoke={args.smoke} "
        f"seed_files={len(corpus)} target_inputs={target_steps} "
        f"per_input_timeout={args.timeout:.1f}s cst_roundtrip={run_cst}"
    )

    inputs_fuzzed = 0
    crashes = 0
    timeouts = 0
    json_errors = 0
    cst_checked = 0
    cst_failures = 0
    cst_crashes = 0
    cst_timeouts = 0
    op_counts: dict[str, int] = {name: 0 for name, _ in MUTATORS}
    op_counts["edge_case"] = 0
    failures: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="mo_v4_grammar_fuzz_") as td:
        td_path = pathlib.Path(td)
        valid_utf8_dir = td_path / "valid_utf8"
        valid_utf8_dir.mkdir(parents=True, exist_ok=True)
        chk_file = td_path / "fuzz_case.mojo"

        cases: list[tuple[str, str, bytes]] = []
        # Deterministic edge cases first (capped to target_steps).
        for ename, edata in EDGE_CASES:
            if len(cases) >= target_steps:
                break
            cases.append((ename, "edge_case", edata))
            op_counts["edge_case"] += 1

        # Seeded mutations over real files from mo_v4, stdlib/builtin, mojo-parser.
        idx = 0
        while len(cases) < target_steps:
            src_name, src_path = rng.choice(corpus)
            try:
                raw = src_path.read_bytes()
            except OSError:
                continue
            n_muts = rng.choice((1, 1, 2, 3))
            mut_names: list[str] = []
            mutated = raw
            for _ in range(n_muts):
                # Ensure all mutation operators get exercised evenly.
                if idx < len(MUTATORS) and len(mut_names) == 0:
                    mname, mfn = MUTATORS[idx]
                else:
                    mname, mfn = rng.choice(MUTATORS)
                mutated = mfn(mutated, rng)
                mut_names.append(mname)
                op_counts[mname] += 1
            # Keep pathological expansions bounded (< 128 KiB) except explicit deep-nesting tests.
            if len(mutated) > 131_072 and "deep_nesting" not in mut_names:
                mutated = mutated[:131_072]
            cases.append((f"{src_name}#{idx}", "+".join(mut_names), mutated))
            idx += 1

        for ci, (label, ops, payload) in enumerate(cases):
            chk_file.write_bytes(payload)
            inputs_fuzzed += 1

            # Save valid-UTF-8 cases (excluding raw NUL-free? Mojo handles NUL in String) for CST harness.
            try:
                _ = payload.decode("utf-8")
                (valid_utf8_dir / f"case_{ci:04d}.mojo").write_bytes(payload)
            except UnicodeDecodeError:
                pass

            cmd = [str(check_bin), "--output-format", "json"]
            if args.cache_dir:
                cmd.extend(["--cache-dir", args.cache_dir])
            cmd.append(str(chk_file))

            try:
                proc = subprocess.run(
                    cmd,
                    cwd=str(REPO_ROOT),
                    capture_output=True,
                    timeout=args.timeout,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                timeouts += 1
                rec = {
                    "kind": "timeout",
                    "case": label,
                    "ops": ops,
                    "byte_len": len(payload),
                    "preview_hex": payload[:128].hex(),
                }
                failures.append(rec)
                if len(failures) <= args.max_failures:
                    print(f"TIMEOUT {label} ops={ops} bytes={len(payload)}")
                continue

            if proc.returncode not in (0, 1):
                crashes += 1
                rec = {
                    "kind": "crash",
                    "case": label,
                    "ops": ops,
                    "rc": proc.returncode,
                    "byte_len": len(payload),
                    "stderr": proc.stderr.decode("utf-8", errors="replace")[-400:],
                    "preview_hex": payload[:128].hex(),
                }
                failures.append(rec)
                if len(failures) <= args.max_failures:
                    print(f"CRASH rc={proc.returncode} {label} ops={ops} bytes={len(payload)}")
                continue

            try:
                out_str = proc.stdout.decode("utf-8", errors="strict")
                _ = json.loads(out_str)
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                json_errors += 1
                rec = {
                    "kind": "invalid_json",
                    "case": label,
                    "ops": ops,
                    "rc": proc.returncode,
                    "detail": str(exc),
                    "stdout_preview": proc.stdout[:200].decode("utf-8", errors="replace"),
                    "preview_hex": payload[:128].hex(),
                }
                failures.append(rec)
                if len(failures) <= args.max_failures:
                    print(f"INVALID_JSON {label} ops={ops}: {exc}")

        # 2. CST 3-mode round-trip integrity on valid-UTF-8 mutated inputs.
        if run_cst:
            harness_bin, build_err = build_cst_harness(td_path)
            if harness_bin is None:
                cst_crashes += 1
                failures.append({"kind": "cst_harness_build_error", "detail": build_err})
                print(f"FAIL CST harness build: {build_err}", file=sys.stderr)
            else:
                # Run per file inside valid_utf8_dir? Run in single pass with generous per-batch timeout
                # (falls back to per-file isolation only if batch crashes or times out!).
                valid_files = sorted(valid_utf8_dir.glob("*.mojo"))
                batch_timeout = max(args.timeout, args.timeout * max(1, len(valid_files)) * 0.25)
                try:
                    cproc = subprocess.run(
                        [str(harness_bin), str(valid_utf8_dir)],
                        cwd=str(REPO_ROOT),
                        capture_output=True,
                        text=True,
                        timeout=batch_timeout,
                        check=False,
                    )
                    m = re.search(r"CST_SUMMARY checked=(\d+) failed=(\d+)", cproc.stdout)
                    if m:
                        cst_checked = int(m.group(1))
                        cst_failures = int(m.group(2))
                    if cproc.returncode != 0 or cst_failures > 0:
                        if not m:
                            # Isolate exact offending file(s) one by one.
                            iso_dir = td_path / "iso"
                            iso_dir.mkdir(exist_ok=True)
                            for vf in valid_files:
                                for old in iso_dir.glob("*.mojo"):
                                    old.unlink()
                                target = iso_dir / vf.name
                                target.write_bytes(vf.read_bytes())
                                try:
                                    ip = subprocess.run(
                                        [str(harness_bin), str(iso_dir)],
                                        cwd=str(REPO_ROOT),
                                        capture_output=True,
                                        text=True,
                                        timeout=args.timeout,
                                        check=False,
                                    )
                                    cst_checked += 1
                                    if ip.returncode != 0:
                                        cst_crashes += 1
                                        ci_num = int(vf.stem.split("_")[1])
                                        clabel, cops, cdata = cases[ci_num]
                                        failures.append(
                                            {
                                                "kind": "cst_crash",
                                                "case": clabel,
                                                "ops": cops,
                                                "rc": ip.returncode,
                                                "detail": (ip.stderr or ip.stdout)[-300:],
                                                "preview_hex": cdata[:128].hex(),
                                            }
                                        )
                                        if len(failures) <= args.max_failures:
                                            print(f"CST_CRASH rc={ip.returncode} {clabel} ops={cops}")
                                except subprocess.TimeoutExpired:
                                    cst_timeouts += 1
                                    ci_num = int(vf.stem.split("_")[1])
                                    clabel, cops, cdata = cases[ci_num]
                                    failures.append(
                                        {
                                            "kind": "cst_timeout",
                                            "case": clabel,
                                            "ops": cops,
                                            "preview_hex": cdata[:128].hex(),
                                        }
                                    )
                        else:
                            for line in cproc.stdout.splitlines():
                                if line.startswith("CST_MISMATCH"):
                                    failures.append({"kind": "cst_mismatch", "detail": line})
                                    if len(failures) <= args.max_failures:
                                        print(line)
                except subprocess.TimeoutExpired:
                    cst_timeouts += 1
                    failures.append({"kind": "cst_batch_timeout", "files": len(valid_files)})
                    print(f"CST_TIMEOUT batch of {len(valid_files)} files")

        # Optional full integration corpus suite.
        cst_corpus_ok: bool | None = None
        if args.run_cst_corpus:
            if str(TOOLS_DIR) not in sys.path:
                sys.path.insert(0, str(TOOLS_DIR))
            from v4_layer_cache import (
                compute_env_hash,
                ensure_staged_layers,
                get_mojo_version,
                open_compile_lock,
                resolve_env_dir,
                resolve_mojo_env,
            )

            mojo_bin, env = resolve_mojo_env(REPO_ROOT)
            mojo_ver = get_mojo_version(mojo_bin, env, REPO_ROOT)
            env_dir = resolve_env_dir(mojo_bin, env)
            env_hash = compute_env_hash(mojo_ver, env_dir)
            stage_dir, _ = ensure_staged_layers(
                REPO_ROOT, mojo_bin, env, mojo_ver, env_dir, env_hash,
                requested_layers=["base", "syntax"], force=False, verbose=False,
            )
            corpus_bin = td_path / "test_cst_corpus"
            with open_compile_lock() as lock_fh:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
                bp = subprocess.run(
                    [
                        mojo_bin, "build", "-O2", "--Werror", "-j", "4",
                        "-I", str(stage_dir),
                        str(REPO_ROOT / "tests" / "v4" / "integration" / "test_cst_corpus.mojo"),
                        "-o", str(corpus_bin),
                    ],
                    cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, check=False,
                )
            if bp.returncode != 0:
                cst_corpus_ok = False
                failures.append({"kind": "cst_corpus_build_fail", "detail": bp.stderr[-400:]})
            else:
                rp = subprocess.run(
                    [str(corpus_bin)],
                    cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, timeout=120, check=False,
                )
                cst_corpus_ok = rp.returncode == 0
                if rp.stdout:
                    print(rp.stdout.strip())
                if not cst_corpus_ok:
                    failures.append({"kind": "cst_corpus_run_fail", "rc": rp.returncode, "stderr": rp.stderr[-400:]})

    wall = time.monotonic() - t0
    summary = {
        "seed": args.seed,
        "smoke": args.smoke,
        "seed_files": len(corpus),
        "inputs_fuzzed": inputs_fuzzed,
        "crashes": crashes,
        "timeouts": timeouts,
        "json_errors": json_errors,
        "cst_checked": cst_checked,
        "cst_roundtrip_failures": cst_failures,
        "cst_crashes": cst_crashes,
        "cst_timeouts": cst_timeouts,
        "cst_corpus_pass": cst_corpus_ok,
        "op_counts": op_counts,
        "wall_s": round(wall, 3),
        "failures": failures,
    }

    print(
        f"[grammar-fuzz] SUMMARY inputs_fuzzed={inputs_fuzzed} "
        f"crashes={crashes} timeouts={timeouts} json_errors={json_errors} "
        f"cst_checked={cst_checked} cst_failures={cst_failures} "
        f"cst_crashes={cst_crashes} cst_timeouts={cst_timeouts} "
        f"wall={wall:.2f}s"
    )

    if args.json_out:
        out_path = pathlib.Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    ok = (
        crashes == 0
        and timeouts == 0
        and json_errors == 0
        and cst_failures == 0
        and cst_crashes == 0
        and cst_timeouts == 0
        and (cst_corpus_ok is not False)
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
