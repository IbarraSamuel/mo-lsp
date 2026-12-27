#!/usr/bin/env python3
"""Import upstream `Mojo/test/mojo-parser/*.mojo` lit tests into a JSON manifest.

Parses all `.mojo` files recursively under `MO_V4_MODULAR_DIR/Mojo/test/mojo-parser`,
extracting `RUN:` directives, compiler flags, `CHECK*:` assertions, and
`expected-{error,warning,note,remark}` assertions (including `@below`, `@above`,
`@+N`, `@-N`, `@times(N)`, and `-re` with nested `{{...}}`).
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
import shlex
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODULAR_DIR = os.environ.get("MO_V4_MODULAR_DIR", "/home/antigravity/deps/modular")
DEFAULT_OUTPUT = str(REPO_ROOT / "tests" / "v4" / "conformance" / "lit_manifest.json")

RUN_RE = re.compile(r"^\s*(?:#|//)\s*RUN:\s*(.*)$")
COMMENT_ONLY_RE = re.compile(r"^\s*(?:#|//)")
SPLIT_SEP_RE = re.compile(r"^\s*(?:#\s*//|//)\s*-{5,}\s*$|^\s*#\s*-{5}\s*$")
EXPECTED_HEADER_RE = re.compile(
    r"(?:#|//)\s*expected-(error|warning|note|remark)(-re)?\b([^\{]*)\{\{"
)
CHECK_LINE_RE = re.compile(
    r"^\s*(?:#|//)\s*([A-Z][A-Z0-9_-]*?)(?:-(NEXT|DAG|NOT|LABEL|SAME|EMPTY|COUNT-\d+))?:\s*(.*)$"
)
LINE_EXPR_RE = re.compile(r"\[\[@LINE(?:([+-])(\d+))?\]\]")
COL_HEADER_RE = re.compile(r"^(\d+|\{\{\[0-9\]\+\}\}|\{\{\\d\+\}\}):\s*")
DIAG_SEV_RE = re.compile(r"\b(error|warning|note|remark):\s*(.*)$")
IR_CHECK_RE = re.compile(r"\b(?:lit|kgen|hlcf|pop|mo)\.[a-z_]+|func\.func|module\s*\{")


def extract_balanced_double_braces(text: str, open_pos: int) -> tuple[str, int] | None:
    """Extract content between balanced `{{` and `}}`, starting at `open_pos`."""
    if text[open_pos : open_pos + 2] != "{{":
        return None
    depth = 1
    i = open_pos + 2
    n = len(text)
    while i < n:
        if text[i : i + 2] == "{{":
            depth += 1
            i += 2
        elif text[i : i + 2] == "}}":
            depth -= 1
            if depth == 0:
                return (text[open_pos + 2 : i], i + 2)
            i += 2
        else:
            i += 1
    return None


def filecheck_pattern_to_regex(pattern: str) -> str:
    """Convert a FileCheck / MLIR `-re` string (literal text + `{{regex}}`) to Python regex."""
    parts: list[str] = []
    i = 0
    n = len(pattern)
    while i < n:
        pos = pattern.find("{{", i)
        if pos < 0:
            parts.append(re.escape(pattern[i:]))
            break
        if pos > i:
            parts.append(re.escape(pattern[i:pos]))
        extracted = extract_balanced_double_braces(pattern, pos)
        if extracted is None:
            parts.append(re.escape(pattern[pos:]))
            break
        inner, end_pos = extracted
        parts.append(f"(?:{inner})")
        i = end_pos
    return "".join(parts)


def parse_run_lines(lines: list[str]) -> list[str]:
    """Extract `RUN:` lines, joining trailing backslash continuations."""
    runs: list[str] = []
    i = 0
    n = len(lines)
    while i < n:
        m = RUN_RE.match(lines[i])
        if m:
            cmd = m.group(1)
            while cmd.rstrip().endswith("\\") and i + 1 < n:
                cmd = cmd.rstrip()[:-1].rstrip()
                i += 1
                nxt = re.sub(r"^\s*(?:#|//)\s*(?:RUN:\s*)?", "", lines[i])
                cmd = f"{cmd} {nxt}"
            runs.append(cmd.strip())
        i += 1
    return runs


def split_pipeline(cmd: str) -> list[str]:
    """Split a shell-ish RUN command on `|` (outside quotes)."""
    stages: list[str] = []
    cur: list[str] = []
    quote: str | None = None
    i = 0
    while i < len(cmd):
        ch = cmd[i]
        if quote:
            cur.append(ch)
            if ch == quote and (i == 0 or cmd[i - 1] != "\\"):
                quote = None
        else:
            if ch in ("'", '"'):
                quote = ch
                cur.append(ch)
            elif ch == "|":
                stages.append("".join(cur).strip())
                cur = []
            else:
                cur.append(ch)
        i += 1
    if cur:
        stages.append("".join(cur).strip())
    return stages


def tokenize_safe(segment: str) -> list[str]:
    try:
        return shlex.split(segment)
    except ValueError:
        return segment.split()


def analyze_run(raw: str, test_dir: Path) -> dict[str, Any]:
    """Extract tool, flags, includes, FileCheck options, and multi-file markers from one RUN line."""
    stages = split_pipeline(raw)
    primary = stages[0] if stages else raw
    tokens = tokenize_safe(primary)

    uses_not = False
    expects_crash = False
    idx = 0
    while idx < len(tokens) and tokens[idx] in ("not", "--crash", "env"):
        if tokens[idx] == "not":
            uses_not = True
        elif tokens[idx] == "--crash":
            expects_crash = True
        idx += 1
    # Also detect `not --crash` anywhere before compiler substitution.
    if re.search(r"\bnot\s+--crash\b", primary):
        expects_crash = True

    tool = "other"
    if "%parse-mojo-isolated" in primary:
        tool = "parse-mojo-isolated"
    elif "%precompile-mojo-isolated" in primary:
        tool = "precompile-mojo-isolated"
    elif "%mojo-docs-isolated" in primary:
        tool = "mojo-docs-isolated"
    elif "mojo-lsp-server" in primary:
        tool = "mojo-lsp-server"
    elif "kgen-opt" in primary:
        tool = "kgen-opt"
    elif re.search(r"\bmojo\b", primary):
        tool = "mojo-other"

    include_dirs_raw: list[str] = []
    include_dirs_resolved: list[str] = []
    defines: list[str] = []
    experimental_flags: list[str] = []
    compiler_flags: list[str] = []
    target: str | None = None
    verify_diagnostics = False
    split_input_file = False
    uses_temp_file = "%t" in raw
    uses_kgen_opt = any("kgen-opt" in s for s in stages[1:]) or tool == "kgen-opt"
    kgen_opt_verify = False
    kgen_opt_flags: list[str] = []
    uses_filecheck = False
    filecheck_prefixes: list[str] = []
    implicit_check_not: list[str] = []
    primary_redirects_stderr = "2>&1" in primary

    # Parse primary stage flags (before FileCheck/kgen-opt pipe).
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok in ("-verify-diagnostics", "--verify-diagnostics"):
            verify_diagnostics = True
        elif tok in ("-split-input-file", "--split-input-file"):
            split_input_file = True
        elif tok == "-I" and i + 1 < len(tokens):
            val = tokens[i + 1]
            include_dirs_raw.append(val)
            if "%t" not in val:
                include_dirs_resolved.append(val.replace("%S", str(test_dir)))
            i += 1
        elif tok.startswith("-I") and len(tok) > 2:
            val = tok[2:]
            include_dirs_raw.append(val)
            if "%t" not in val:
                include_dirs_resolved.append(val.replace("%S", str(test_dir)))
        elif tok.startswith("-mojo-search-paths=") or tok == "-mojo-search-paths":
            if tok == "-mojo-search-paths" and i + 1 < len(tokens):
                val = tokens[i + 1]
                i += 1
            else:
                val = tok.split("=", 1)[1]
            for part in val.split(","):
                part = part.strip()
                if part:
                    include_dirs_raw.append(part)
                    if "%t" not in part:
                        include_dirs_resolved.append(part.replace("%S", str(test_dir)))
        elif tok == "-D" and i + 1 < len(tokens):
            defines.append(tokens[i + 1])
            i += 1
        elif tok.startswith("-D") and len(tok) > 2:
            defines.append(tok[2:])
        elif tok in ("--target", "-target") and i + 1 < len(tokens):
            target = tokens[i + 1]
            i += 1
        elif tok.startswith("--target=") or tok.startswith("-target="):
            target = tok.split("=", 1)[1]
        elif tok in ("--max-expr-nesting-depth", "-max-expr-nesting-depth") and i + 1 < len(tokens):
            compiler_flags.append(f"--max-expr-nesting-depth={tokens[i + 1]}")
            i += 1
        elif tok.startswith(("--max-expr-nesting-depth=", "-max-expr-nesting-depth=")):
            compiler_flags.append("--max-expr-nesting-depth=" + tok.split("=", 1)[1])
        elif tok.startswith("--experimental-") or tok.startswith("-experimental-"):
            experimental_flags.append(tok)
        elif tok in ("--diagnostic-format", "-diagnostic-format") and i + 1 < len(tokens):
            compiler_flags.append(f"--diagnostic-format={tokens[i + 1]}")
            i += 1
        elif tok.startswith(("--diagnostic-format=", "-diagnostic-format=")):
            compiler_flags.append("--diagnostic-format=" + tok.split("=", 1)[1])
        elif tok in ("--ignore-deprecated", "-ignore-deprecated") and i + 1 < len(tokens):
            compiler_flags.append(f"--ignore-deprecated={tokens[i + 1]}")
            i += 1
        elif tok.startswith(("--ignore-deprecated=", "-ignore-deprecated=")):
            compiler_flags.append("--ignore-deprecated=" + tok.split("=", 1)[1])
        elif tok in ("--max-notes-per-diagnostic", "-max-notes-per-diagnostic") and i + 1 < len(tokens):
            compiler_flags.append(f"--max-notes-per-diagnostic={tokens[i + 1]}")
            i += 1
        elif tok.startswith(("--max-notes-per-diagnostic=", "-max-notes-per-diagnostic=")):
            compiler_flags.append("--max-notes-per-diagnostic=" + tok.split("=", 1)[1])
        elif tok in (
            "-Werror",
            "-Wno-error",
            "-warn-on-unstable-apis",
            "--warn-on-unstable-apis",
            "--diagnose-missing-doc-strings",
            "-diagnose-missing-doc-strings",
            "--disable-warnings",
            "-disable-warnings",
            "--use-mlir-diagnostics",
            "-use-mlir-diagnostics",
            "-lsp",
            "--lsp",
            "-verify-parameters",
            "--verify-parameters",
            "--kgen-print-inline-type-values",
            "-mlir-print-debuginfo",
            "--mlir-print-debuginfo",
        ) or tok.startswith(("-namespace=", "-debug-level", "--debug-level")):
            compiler_flags.append(tok)
        i += 1

    # Parse downstream stages (kgen-opt, FileCheck).
    for stage in stages[1:]:
        stoks = tokenize_safe(stage)
        if "kgen-opt" in stage:
            for st in stoks:
                if st in ("-verify-diagnostics", "--verify-diagnostics"):
                    kgen_opt_verify = True
                elif st in ("-split-input-file", "--split-input-file"):
                    split_input_file = True
                elif st.startswith("-"):
                    kgen_opt_flags.append(st)
        if "FileCheck" in stage:
            uses_filecheck = True
            j = 0
            while j < len(stoks):
                st = stoks[j]
                if st == "--check-prefix" and j + 1 < len(stoks):
                    filecheck_prefixes.append(stoks[j + 1])
                    j += 1
                elif st.startswith("--check-prefix="):
                    filecheck_prefixes.append(st.split("=", 1)[1])
                elif st == "--check-prefixes" and j + 1 < len(stoks):
                    filecheck_prefixes.extend(p.strip() for p in stoks[j + 1].split(",") if p.strip())
                    j += 1
                elif st.startswith("--check-prefixes="):
                    filecheck_prefixes.extend(
                        p.strip() for p in st.split("=", 1)[1].split(",") if p.strip()
                    )
                elif st == "--implicit-check-not" and j + 1 < len(stoks):
                    implicit_check_not.append(stoks[j + 1])
                    j += 1
                elif st.startswith("--implicit-check-not="):
                    implicit_check_not.append(st.split("=", 1)[1])
                j += 1
    if uses_filecheck and not filecheck_prefixes:
        filecheck_prefixes = ["CHECK"]

    # Shell commands chained with `&&` / `;` or temp scaffolding indicate multi-file setup.
    is_chained_setup = bool(
        re.search(r"\b(mkdir|cp|mv|rm|cat|echo|touch|split-file)\b", raw)
    )
    if tool == "kgen-opt" and verify_diagnostics:
        kgen_opt_verify = True

    return {
        "raw": raw,
        "tool": tool,
        "uses_not": uses_not,
        "expects_crash": expects_crash,
        "uses_filecheck": uses_filecheck,
        "filecheck_prefixes": sorted(set(filecheck_prefixes)),
        "implicit_check_not": implicit_check_not,
        "uses_kgen_opt": uses_kgen_opt,
        "kgen_opt_verify": kgen_opt_verify,
        "kgen_opt_flags": kgen_opt_flags,
        "verify_diagnostics": verify_diagnostics,
        "split_input_file": split_input_file,
        "uses_temp_file": uses_temp_file,
        "is_chained_setup": is_chained_setup,
        "primary_redirects_stderr": primary_redirects_stderr,
        "include_dirs_raw": include_dirs_raw,
        "include_dirs": include_dirs_resolved,
        "defines": defines,
        "target": target,
        "experimental_flags": experimental_flags,
        "compiler_flags": compiler_flags,
    }


def resolve_below_line(lines: list[str], from_idx0: int) -> int:
    """Resolve `@below` (1-based line number) skipping blank and comment-only lines."""
    i = from_idx0 + 1
    while i < len(lines):
        stripped = lines[i].strip()
        if stripped and not COMMENT_ONLY_RE.match(lines[i]):
            return i + 1
        i += 1
    return min(len(lines), from_idx0 + 2)


def resolve_above_line(lines: list[str], from_idx0: int) -> int:
    """Resolve `@above` (1-based line number) skipping blank and comment-only lines upward."""
    i = from_idx0 - 1
    while i >= 0:
        stripped = lines[i].strip()
        if stripped and not COMMENT_ONLY_RE.match(lines[i]):
            return i + 1
        i -= 1
    return max(1, from_idx0)


def extract_expected_diagnostics(lines: list[str]) -> list[dict[str, Any]]:
    """Extract all `expected-{error,warning,note,remark}` assertions from a file."""
    out: list[dict[str, Any]] = []
    for idx0, line in enumerate(lines):
        # Support multiple expected-* assertions on a line if ever present.
        pos = 0
        while True:
            m = EXPECTED_HEADER_RE.search(line, pos)
            if not m:
                break
            severity = m.group(1)
            is_regex = bool(m.group(2))
            mods = m.group(3) or ""
            open_pos = m.end() - 2
            extracted = extract_balanced_double_braces(line, open_pos)
            if extracted is None:
                break
            raw_msg, end_pos = extracted
            pos = end_pos

            count = 1
            times_m = re.search(r"@times\((\d+)\)", mods)
            if times_m:
                count = int(times_m.group(1))
            else:
                num_m = re.search(r"\b(\d+)\b", re.sub(r"@[+-]\d+", "", mods))
                if num_m:
                    count = int(num_m.group(1))

            loc_spec = "same"
            target_line = idx0 + 1
            off_m = re.search(r"@([+-])(\d+)", mods)
            if off_m:
                sign = 1 if off_m.group(1) == "+" else -1
                delta = int(off_m.group(2))
                target_line = idx0 + 1 + sign * delta
                loc_spec = f"@{off_m.group(1)}{delta}"
            elif "@below" in mods:
                target_line = resolve_below_line(lines, idx0)
                loc_spec = "@below"
            elif "@above" in mods:
                target_line = resolve_above_line(lines, idx0)
                loc_spec = "@above"
            elif "@line" in mods:
                loc_spec = "@line"

            pattern = filecheck_pattern_to_regex(raw_msg) if is_regex else raw_msg
            out.append(
                {
                    "severity": severity,
                    "line": target_line,
                    "col": None,
                    "count": count,
                    "is_regex": is_regex,
                    "pattern": pattern,
                    "raw_message": raw_msg,
                    "source_line": idx0 + 1,
                    "loc_spec": loc_spec,
                }
            )
    return out


def extract_check_assertions(
    lines: list[str],
    active_prefixes: set[str],
) -> tuple[list[dict[str, Any]], int]:
    """Extract diagnostic `CHECK*:` assertions and count IR-style `CHECK` lines."""
    prefixes = active_prefixes or {"CHECK"}
    diag_checks: list[dict[str, Any]] = []
    ir_check_count = 0

    for idx0, line in enumerate(lines):
        m = CHECK_LINE_RE.match(line)
        if not m:
            continue
        prefix = m.group(1)
        if prefix not in prefixes:
            continue
        modifier = m.group(2) or ""
        kind = f"CHECK-{modifier}" if modifier else "CHECK"
        body = m.group(3).strip()
        if not body:
            continue

        if IR_CHECK_RE.search(body) and not DIAG_SEV_RE.search(body):
            ir_check_count += 1
            continue

        is_negated = modifier == "NOT"
        target_line: int | None = None
        col: int | None = None
        remaining = body

        lm = LINE_EXPR_RE.match(remaining)
        if lm:
            sign_s, num_s = lm.group(1), lm.group(2)
            delta = int(num_s) if num_s else 0
            if sign_s == "-":
                delta = -delta
            target_line = idx0 + 1 + delta
            remaining = remaining[lm.end() :].lstrip(":")
            cm = COL_HEADER_RE.match(remaining)
            if cm:
                col_tok = cm.group(1)
                if col_tok.isdigit():
                    col = int(col_tok)
                remaining = remaining[cm.end() :]

        sm = DIAG_SEV_RE.search(remaining)
        if sm:
            severity = sm.group(1)
            raw_msg = sm.group(2).strip()
            has_regex = "{{" in raw_msg and "}}" in raw_msg
            pattern = filecheck_pattern_to_regex(raw_msg) if has_regex else raw_msg
            diag_checks.append(
                {
                    "kind": kind,
                    "prefix": prefix,
                    "negated": is_negated,
                    "severity": severity,
                    "line": target_line,
                    "col": col,
                    "is_regex": has_regex,
                    "pattern": pattern,
                    "raw": body,
                    "source_line": idx0 + 1,
                }
            )
        elif re.match(r"^(?:error|warning|note|remark):?\s*$", remaining) and is_negated:
            sev = remaining.rstrip(":").strip()
            diag_checks.append(
                {
                    "kind": kind,
                    "prefix": prefix,
                    "negated": True,
                    "severity": sev,
                    "line": None,
                    "col": None,
                    "is_regex": False,
                    "pattern": "",
                    "raw": body,
                    "source_line": idx0 + 1,
                }
            )
        elif IR_CHECK_RE.search(body):
            ir_check_count += 1

    return (diag_checks, ir_check_count)


def classify_test(
    runs: list[dict[str, Any]],
    expected_diags: list[dict[str, Any]],
    check_diags: list[dict[str, Any]],
    has_split_flag: bool,
) -> tuple[str, bool, str | None, str]:
    """Return `(classification, runnable, skip_reason, expect_mode)`."""
    if not runs:
        return ("skip", False, "helper_no_run", "skip")

    if has_split_flag:
        return ("skip", False, "split_input_file", "skip")

    parse_runs = [r for r in runs if r["tool"] == "parse-mojo-isolated"]
    if not parse_runs:
        if any(r["tool"] == "precompile-mojo-isolated" for r in runs):
            return ("skip", False, "precompile_package_test", "skip")
        if any(r["tool"] == "mojo-docs-isolated" for r in runs):
            return ("skip", False, "mojo_doc_test", "skip")
        if any(r["tool"] == "mojo-lsp-server" for r in runs):
            return ("skip", False, "lsp_server_test", "skip")
        if any(r["tool"] == "kgen-opt" for r in runs):
            return ("skip", False, "kgen_opt_only", "skip")
        return ("skip", False, "uses_external_tool", "skip")

    # Skip tests that construct multi-file workspaces in %t or run precompile scaffolding.
    if any(r["tool"] == "precompile-mojo-isolated" for r in runs):
        return ("skip", False, "precompile_package_test", "skip")
    if any(r["uses_temp_file"] and r["is_chained_setup"] for r in runs):
        return ("skip", False, "multi_file_temp_dir", "skip")
    # Also skip if a parse-only run consumes a temp file directly instead of %s.
    if all(("%s" not in r["raw"] and r["uses_temp_file"]) for r in parse_runs):
        return ("skip", False, "multi_file_temp_dir", "skip")
    # Skip if an unresolved `-I` directory contains `%t`.
    if any(any("%t" in inc for inc in r["include_dirs_raw"]) for r in parse_runs):
        return ("skip", False, "multi_file_temp_dir", "skip")

    # Distinguish direct parser `-verify-diagnostics` from `kgen-opt -verify-diagnostics`
    # (including two-line `# RUN: %parse-mojo-isolated ... -o %t.mlir` + `# RUN: kgen-opt %t.mlir ... -verify-diagnostics`).
    direct_verify_runs = [r for r in parse_runs if r["verify_diagnostics"] and not r["uses_kgen_opt"]]
    kgen_verify_runs = [r for r in runs if r["kgen_opt_verify"]]

    if direct_verify_runs:
        return ("runnable_verify_diagnostics", True, None, "verify_diagnostics")

    if kgen_verify_runs and not any(
        (not r["uses_kgen_opt"] and r["uses_not"]) for r in parse_runs
    ):
        # If there are also plain parse-ok runs, prefer checking kgen verify separately via skip+metadata.
        return ("skip", False, "kgen_opt_verify_diagnostics", "skip")

    diag_check_runs = [
        r for r in parse_runs if not r["uses_kgen_opt"] and r["uses_filecheck"] and (r["uses_not"] or r["primary_redirects_stderr"])
    ]
    if diag_check_runs and check_diags:
        return ("runnable_check_diagnostics", True, None, "check_diagnostics")

    not_runs = [r for r in parse_runs if not r["uses_kgen_opt"] and r["uses_not"]]
    if not_runs:
        if any(r["expects_crash"] for r in not_runs):
            return ("skip", False, "expects_compiler_crash", "skip")
        return ("runnable_expect_fail", True, None, "error")

    if expected_diags:
        # Rare case: expected-* exists without explicit -verify-diagnostics (e.g. kgen-opt or implicit).
        if kgen_verify_runs or any(r["uses_kgen_opt"] for r in parse_runs):
            return ("skip", False, "kgen_opt_verify_diagnostics", "skip")
        return ("runnable_verify_diagnostics", True, None, "verify_diagnostics")

    if check_diags and any(r["primary_redirects_stderr"] or r["uses_not"] for r in parse_runs):
        return ("runnable_check_diagnostics", True, None, "check_diagnostics")

    # Plain single-file `%parse-mojo-isolated %s` (with optional IR FileCheck).
    if any(not r["uses_kgen_opt"] or not r["kgen_opt_verify"] for r in parse_runs):
        return ("runnable_parse_ok", True, None, "ok")

    return ("skip", False, "unclassified", "skip")


def select_primary_run(runs: list[dict[str, Any]], classification: str) -> dict[str, Any] | None:
    """Pick the most relevant RUN entry for extracting `-I`, `-D`, `--target`, flags."""
    parse_runs = [r for r in runs if r["tool"] == "parse-mojo-isolated"]
    if classification == "runnable_verify_diagnostics":
        cand = [r for r in parse_runs if r["verify_diagnostics"] and not r["uses_kgen_opt"]]
        return cand[0] if cand else (parse_runs[0] if parse_runs else None)
    if classification == "runnable_check_diagnostics":
        cand = [r for r in parse_runs if r["uses_filecheck"] and (r["uses_not"] or r["primary_redirects_stderr"])]
        return cand[0] if cand else (parse_runs[0] if parse_runs else None)
    if classification == "runnable_expect_fail":
        cand = [r for r in parse_runs if r["uses_not"] and not r["uses_kgen_opt"]]
        return cand[0] if cand else (parse_runs[0] if parse_runs else None)
    if parse_runs:
        cand = [r for r in parse_runs if not r["uses_kgen_opt"]]
        return cand[0] if cand else parse_runs[0]
    return runs[0] if runs else None


def import_file(path: Path, suite_root: Path) -> dict[str, Any]:
    rel = path.relative_to(suite_root).as_posix()
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()

    raw_runs = parse_run_lines(lines)
    runs = [analyze_run(r, path.parent) for r in raw_runs]

    has_split_flag = any(r["split_input_file"] for r in runs)
    segment_count = 1 + sum(1 for l in lines if SPLIT_SEP_RE.match(l)) if has_split_flag else 1

    active_prefixes: set[str] = set()
    for r in runs:
        if r["uses_not"] or r["primary_redirects_stderr"] or (r["uses_filecheck"] and not r["uses_kgen_opt"]):
            active_prefixes.update(r["filecheck_prefixes"])
    if not active_prefixes:
        for r in runs:
            active_prefixes.update(r["filecheck_prefixes"])

    expected_diags = extract_expected_diagnostics(lines)
    check_diags, ir_check_count = extract_check_assertions(lines, active_prefixes)
    classification, runnable, skip_reason, expect_mode = classify_test(
        runs, expected_diags, check_diags, has_split_flag
    )
    primary = select_primary_run(runs, classification)

    include_dirs = sorted(set(primary["include_dirs"])) if primary else []
    defines = primary["defines"] if primary else []
    target = primary["target"] if primary else None
    experimental_flags = sorted(set(primary["experimental_flags"])) if primary else []
    compiler_flags = sorted(set(primary["compiler_flags"])) if primary else []
    uses_not = bool(primary["uses_not"]) if primary else False

    # Keep relative include dirs where possible for manifest clarity.
    include_dirs_rel: list[str] = []
    for inc in include_dirs:
        p = Path(inc)
        try:
            include_dirs_rel.append(p.resolve().relative_to(suite_root.resolve()).as_posix())
        except (ValueError, OSError):
            include_dirs_rel.append(inc)

    return {
        "id": rel,
        "path": rel,
        "abs_path": str(path),
        "classification": classification,
        "runnable": runnable,
        "skip_reason": skip_reason,
        "expect": expect_mode,
        "uses_not": uses_not,
        "split_input_file": has_split_flag,
        "segment_count": segment_count,
        "has_secondary_kgen_opt": any(r["uses_kgen_opt"] for r in runs),
        "include_dirs": include_dirs,
        "include_dirs_rel": include_dirs_rel,
        "defines": defines,
        "target": target,
        "experimental_flags": experimental_flags,
        "compiler_flags": compiler_flags,
        "filecheck_prefixes": sorted(active_prefixes),
        "implicit_check_not": primary["implicit_check_not"] if primary else [],
        "runs": runs,
        "expected_diagnostics": expected_diags,
        "check_diagnostics": check_diags,
        "ir_check_count": ir_check_count,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Import upstream Mojo/test/mojo-parser lit tests into lit_manifest.json."
    )
    parser.add_argument(
        "--modular-dir",
        default=DEFAULT_MODULAR_DIR,
        help="Modular repo root (env MO_V4_MODULAR_DIR)",
    )
    parser.add_argument(
        "--suite-dir",
        default="",
        help="Override path to mojo-parser test directory",
    )
    parser.add_argument(
        "--out",
        default=DEFAULT_OUTPUT,
        help="Output manifest JSON path",
    )
    args = parser.parse_args(argv)

    suite_root = (
        Path(args.suite_dir)
        if args.suite_dir
        else Path(args.modular_dir) / "Mojo" / "test" / "mojo-parser"
    )
    if not suite_root.is_dir():
        raise SystemExit(f"mojo-parser suite directory not found: {suite_root}")

    mojo_files: list[Path] = []
    for root, dirs, files in os.walk(suite_root):
        dirs.sort()
        for fn in sorted(files):
            if fn.endswith(".mojo"):
                mojo_files.append(Path(root) / fn)

    tests = [import_file(p, suite_root) for p in mojo_files]
    by_class = Counter(t["classification"] for t in tests)
    by_skip = Counter(t["skip_reason"] for t in tests if not t["runnable"])
    runnable_count = sum(1 for t in tests if t["runnable"])
    total_expected = sum(len(t["expected_diagnostics"]) for t in tests)
    total_expected_runnable = sum(
        len(t["expected_diagnostics"]) for t in tests if t["runnable"]
    )
    total_check_diags = sum(len(t["check_diagnostics"]) for t in tests)
    with_includes = sum(1 for t in tests if t["runnable"] and t["include_dirs"])
    with_defines = sum(1 for t in tests if t["runnable"] and t["defines"])
    with_target = sum(1 for t in tests if t["runnable"] and t["target"])
    with_exp_flags = sum(1 for t in tests if t["runnable"] and t["experimental_flags"])

    summary = {
        "total_files": len(tests),
        "runnable": runnable_count,
        "skipped": len(tests) - runnable_count,
        "by_classification": dict(sorted(by_class.items())),
        "by_skip_reason": dict(sorted(by_skip.items())),
        "total_expected_diagnostics": total_expected,
        "runnable_expected_diagnostics": total_expected_runnable,
        "total_check_diagnostics": total_check_diags,
        "runnable_with_include_dirs": with_includes,
        "runnable_with_defines": with_defines,
        "runnable_with_target": with_target,
        "runnable_with_experimental_flags": with_exp_flags,
    }

    manifest = {
        "schema_version": 1,
        "source_dir": str(suite_root),
        "total_files": len(tests),
        "summary": summary,
        "tests": tests,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(
        f"Imported {len(tests)} files -> {out_path}\n"
        f"runnable={runnable_count} skipped={len(tests) - runnable_count}\n"
        f"classifications={summary['by_classification']}\n"
        f"skip_reasons={summary['by_skip_reason']}\n"
        f"expected_diags={total_expected} (runnable={total_expected_runnable}) "
        f"check_diags={total_check_diags}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
