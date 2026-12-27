#!/usr/bin/env python3
"""Parallel runner for `tests/v4/conformance/lit_manifest.json` against `mo-check`.

Matches expected error/warning/note locations, counts, and substring/regex
messages against checker `--output-format json` output, reporting pass/fail/skip
counts and categorized failure summaries.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import re
import resource
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
_ORACLES_DIR = str(Path(__file__).resolve().parent)
if _ORACLES_DIR not in sys.path:
    sys.path.insert(0, _ORACLES_DIR)
import lit_importer  # noqa: E402

DEFAULT_MODULAR_DIR = os.environ.get("MO_V4_MODULAR_DIR", "/home/antigravity/deps/modular")
DEFAULT_MANIFEST = str(REPO_ROOT / "tests" / "v4" / "conformance" / "lit_manifest.json")
DEFAULT_CHECKER_BIN = str(REPO_ROOT / "bin" / "mo-check")

# Split mode also parses `@expected-*` without mutating `lit_importer.py` or `lit_manifest.json`.
SPLIT_EXPECTED_HEADER_RE = re.compile(
    r"(?:#|//)\s*@?expected-(error|warning|note|remark)(-re)?\b([^\{]*)\{\{"
)
_SAFE_MULTI_FILE_SUBDIR_PREFIX = "mo_lit_mf_"

_CAT_PRIORITY: dict[str, int] = {
    "ok": 0,
    "checker_timeout": 2,
    "invalid_json": 3,
    "checker_crash": 4,
}


def _cat_priority(cat: str) -> int:
    return _CAT_PRIORITY.get(cat, 1)


def _pick_higher_priority_cat(cur: str, new: str) -> bool:
    return _cat_priority(new) > _cat_priority(cur)


def normalize_message(msg: str) -> str:
    return " ".join(msg.split())


def pattern_matches(pattern: str, is_regex: bool, message: str) -> bool:
    if not pattern:
        return True
    if is_regex:
        try:
            return re.search(pattern, message) is not None
        except re.error:
            return pattern in message
    return pattern in message or normalize_message(pattern) in normalize_message(message)


def parse_checker_json(stdout: str, target_abs: str) -> tuple[bool, list[dict[str, Any]], str]:
    """Parse mo-check v1 JSON output, flattening nested notes."""
    text = stdout.strip()
    if not text:
        return (False, [], "empty stdout")
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        if start < 0:
            return (False, [], f"non-JSON stdout: {text[:160]}")
        try:
            payload = json.loads(text[start:])
        except json.JSONDecodeError as exc:
            return (False, [], f"invalid JSON stdout: {exc}")
    if not isinstance(payload, dict) or not isinstance(payload.get("diagnostics"), list):
        return (False, [], "JSON missing diagnostics list")

    diags: list[dict[str, Any]] = []
    for rec in payload["diagnostics"]:
        if not isinstance(rec, dict):
            continue
        span = rec.get("span") if isinstance(rec.get("span"), dict) else {}
        diags.append(
            {
                "severity": str(rec.get("severity", "error")).lower(),
                "message": str(rec.get("message", "")),
                "file": str(span.get("file", "") or target_abs),
                "line": int(span.get("line", 0) or 0),
                "col": int(span.get("col", 0) or 0),
            }
        )
        notes = rec.get("notes")
        if isinstance(notes, list):
            for note in notes:
                if not isinstance(note, dict):
                    continue
                nspan = note.get("span") if isinstance(note.get("span"), dict) else {}
                diags.append(
                    {
                        "severity": "note",
                        "message": str(note.get("message", "")),
                        "file": str(nspan.get("file", "") or target_abs),
                        "line": int(nspan.get("line", 0) or 0),
                        "col": int(nspan.get("col", 0) or 0),
                    }
                )
    return (True, diags, "")


def resolve_test_path(entry: dict[str, Any], suite_root: Path) -> Path:
    abs_p = Path(entry.get("abs_path", ""))
    if abs_p.is_file():
        return abs_p
    return suite_root / entry["path"]


def resolve_include_dirs(entry: dict[str, Any], suite_root: Path) -> list[str]:
    out: list[str] = []
    for inc in entry.get("include_dirs", []):
        p = Path(inc)
        if p.is_dir():
            out.append(str(p))
    if not out:
        for rel in entry.get("include_dirs_rel", []):
            p = suite_root / rel
            if p.is_dir():
                out.append(str(p))
    return out


def match_verify_diagnostics(
    expected: list[dict[str, Any]],
    actual: list[dict[str, Any]],
    include_notes: bool = True,
    target_file: str | None = None,
) -> tuple[bool, str, dict[str, Any]]:
    """Match MLIR-style `expected-*` assertions against flattened checker diagnostics.

    When `target_file` is provided, only diagnostics located in that file are matched
    against the entry file's `expected-*` directives (matching single-file
    `-verify-diagnostics`); cross-file diagnostics/notes are reported in `details`.
    """
    exp_items: list[dict[str, Any]] = []
    for e in expected:
        if not include_notes and e["severity"] == "note":
            continue
        count = max(1, int(e.get("count", 1)))
        for _ in range(count):
            exp_items.append(e)

    target_real = os.path.realpath(target_file) if target_file else None
    act_items: list[dict[str, Any]] = []
    cross_file: list[dict[str, Any]] = []
    for d in actual:
        if not include_notes and d["severity"] == "note":
            continue
        dfile = d.get("file") or ""
        if (
            target_real
            and dfile
            and os.path.realpath(dfile) != target_real
            and d["severity"] != "error"
        ):
            cross_file.append(d)
            continue
        act_items.append(d)
    used = [False] * len(act_items)

    missing: list[dict[str, Any]] = []
    loc_only: list[dict[str, Any]] = []
    msg_only: list[dict[str, Any]] = []

    for e in exp_items:
        matched_idx = -1
        for i, d in enumerate(act_items):
            if used[i]:
                continue
            dfile = d.get("file") or ""
            if target_real and dfile and os.path.realpath(dfile) != target_real:
                continue
            if d["severity"] != e["severity"]:
                continue
            if int(d["line"]) != int(e["line"]):
                continue
            if e.get("col") is not None and int(d["col"]) != int(e["col"]):
                continue
            if pattern_matches(e.get("pattern", ""), bool(e.get("is_regex")), d["message"]):
                matched_idx = i
                break
        if matched_idx >= 0:
            used[matched_idx] = True
            continue
        # Diagnose why it missed.
        has_loc = any(
            (not used[i]) and d["severity"] == e["severity"] and int(d["line"]) == int(e["line"])
            for i, d in enumerate(act_items)
        )
        has_msg = any(
            (not used[i])
            and d["severity"] == e["severity"]
            and pattern_matches(e.get("pattern", ""), bool(e.get("is_regex")), d["message"])
            for i, d in enumerate(act_items)
        )
        if has_loc:
            loc_only.append(e)
        elif has_msg:
            msg_only.append(e)
        else:
            missing.append(e)

    unexpected = [act_items[i] for i in range(len(act_items)) if not used[i]]
    details = {
        "expected_count": len(exp_items),
        "actual_count": len(act_items),
        "matched": len(exp_items) - len(missing) - len(loc_only) - len(msg_only),
        "missing": len(missing),
        "message_mismatch": len(loc_only),
        "location_mismatch": len(msg_only),
        "unexpected": len(unexpected),
        "sample_missing": [
            f"{m['severity']}@{m['line']}: {m.get('raw_message', m.get('pattern', ''))[:100]}"
            for m in (missing + loc_only + msg_only)[:3]
        ],
        "sample_unexpected": [
            f"{u['severity']}@{u['line']}:{u['col']}: {u['message'][:100]}"
            for u in unexpected[:3]
        ],
    }
    if cross_file:
        details["cross_file_count"] = len(cross_file)
        details["cross_file_sample"] = [
            f"{c['severity']}@{os.path.basename(c.get('file',''))}:{c['line']}:{c['col']}: {c['message'][:80]}"
            for c in cross_file[:3]
        ]

    if not missing and not loc_only and not msg_only and not unexpected:
        return (True, "ok", details)

    # Assign primary failure category deterministically.
    if loc_only and not missing and not msg_only:
        cat = "message_mismatch"
    elif msg_only and not missing:
        cat = "location_mismatch"
    elif missing or loc_only or msg_only:
        sevs = {x["severity"] for x in (missing + loc_only + msg_only)}
        if "error" in sevs:
            cat = "missing_expected_error"
        elif "warning" in sevs:
            cat = "missing_expected_warning"
        else:
            cat = "missing_expected_note"
    else:
        usevs = {u["severity"] for u in unexpected}
        if "error" in usevs:
            cat = "unexpected_error"
        elif "warning" in usevs:
            cat = "unexpected_warning"
        else:
            cat = "unexpected_note"
    return (False, cat, details)


def match_check_diagnostics(
    checks: list[dict[str, Any]],
    actual: list[dict[str, Any]],
    uses_not: bool,
    exit_code: int,
) -> tuple[bool, str, dict[str, Any]]:
    """Match FileCheck diagnostic assertions against checker diagnostics."""
    has_err = any(d["severity"] == "error" for d in actual)
    if uses_not and exit_code == 0 and not has_err:
        return (
            False,
            "expected_fail_accepted",
            {"reason": "RUN uses `not` but checker exited 0 with 0 errors"},
        )

    ordered_checks = sorted(
        enumerate(checks),
        key=lambda item: (item[1].get("source_line") if item[1].get("source_line") is not None else 0, item[0]),
    )
    has_source_lines = all(c.get("source_line") is not None for c in checks)

    pos_checks = [c for c in checks if not c.get("negated")]
    neg_checks = [c for c in checks if c.get("negated")]

    unmatched_pos: list[str] = []
    violated_neg: list[str] = []
    used = [False] * len(actual)

    def _diag_matches(d: dict[str, Any], c: dict[str, Any]) -> bool:
        if d["severity"] != c["severity"]:
            return False
        if c.get("line") is not None and int(d["line"]) != int(c["line"]):
            return False
        if c.get("col") is not None and int(d["col"]) != int(c["col"]):
            return False
        return pattern_matches(c.get("pattern", ""), bool(c.get("is_regex")), d["message"])

    if has_source_lines and neg_checks and pos_checks:
        # Sequential LLVM FileCheck semantics: CHECK-NOT checks only the slice of
        # actual diagnostics between the preceding and following matched CHECKs.
        matched_idx_by_pos: list[int | None] = [None] * len(ordered_checks)
        cursor = 0
        dag_start = 0
        in_dag = False
        for oi, (_, c) in enumerate(ordered_checks):
            if c.get("negated"):
                in_dag = False
                continue
            is_dag = c.get("kind") == "CHECK-DAG"
            if is_dag and not in_dag:
                dag_start = cursor
                in_dag = True
            elif not is_dag:
                in_dag = False
            search_from = dag_start if is_dag else cursor
            found = -1
            for i in range(search_from, len(actual)):
                if used[i]:
                    continue
                if _diag_matches(actual[i], c):
                    found = i
                    break
            if found >= 0:
                used[found] = True
                matched_idx_by_pos[oi] = found
                if is_dag:
                    cursor = max(cursor, found + 1)
                else:
                    cursor = found + 1
            else:
                unmatched_pos.append(f"{c['severity']}@{c.get('line')}: {c.get('raw', '')[:100]}")

        for oi, (_, c) in enumerate(ordered_checks):
            if not c.get("negated"):
                continue
            lo = 0
            for pi in range(oi - 1, -1, -1):
                if matched_idx_by_pos[pi] is not None:
                    lo = matched_idx_by_pos[pi] + 1  # type: ignore[operator]
                    break
            hi = len(actual)
            for ni in range(oi + 1, len(ordered_checks)):
                if matched_idx_by_pos[ni] is not None:
                    hi = matched_idx_by_pos[ni]  # type: ignore[assignment]
                    break
            for d in actual[lo:hi]:
                if d["severity"] != c["severity"]:
                    continue
                if not c.get("pattern") or pattern_matches(
                    c.get("pattern", ""), bool(c.get("is_regex")), d["message"]
                ):
                    violated_neg.append(f"{c['kind']} matched {d['severity']}@{d['line']}: {d['message'][:80]}")
                    break
    else:
        for c in pos_checks:
            found = -1
            for i, d in enumerate(actual):
                if used[i]:
                    continue
                if _diag_matches(d, c):
                    found = i
                    break
            if found >= 0:
                used[found] = True
            else:
                unmatched_pos.append(f"{c['severity']}@{c.get('line')}: {c.get('raw', '')[:100]}")

        for c in neg_checks:
            for d in actual:
                if d["severity"] != c["severity"]:
                    continue
                if not c.get("pattern") or pattern_matches(
                    c.get("pattern", ""), bool(c.get("is_regex")), d["message"]
                ):
                    violated_neg.append(f"{c['kind']} matched {d['severity']}@{d['line']}: {d['message'][:80]}")
                    break

    details = {
        "positive_checks": len(pos_checks),
        "negative_checks": len(neg_checks),
        "unmatched_positive": unmatched_pos[:3],
        "violated_negative": violated_neg[:3],
        "actual_count": len(actual),
    }
    if not unmatched_pos and not violated_neg:
        return (True, "ok", details)
    if violated_neg and not unmatched_pos:
        return (False, "check_not_violated", details)
    return (False, "check_diag_mismatch", details)


def _extract_raw_run_flags(raw_run: str, fallback_flags: list[str]) -> list[str]:
    """Parse checker flags left-to-right from a RUN command (last -Werror/-Wno-error wins)."""
    import shlex

    primary = raw_run.split("|", 1)[0] if raw_run else ""
    tokens: list[str]
    if primary:
        try:
            tokens = shlex.split(primary)
        except ValueError:
            tokens = primary.split()
    else:
        tokens = list(fallback_flags)

    out: list[str] = []
    werror: bool | None = None
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok == "-Werror":
            werror = True
        elif tok == "-Wno-error":
            werror = False
        elif tok in ("-warn-on-unstable-apis", "--warn-on-unstable-apis"):
            out.append("--warn-on-unstable-apis")
        elif tok in ("--diagnose-missing-doc-strings", "-diagnose-missing-doc-strings"):
            out.append("--diagnose-missing-doc-strings")
        elif tok in ("--disable-warnings", "-disable-warnings"):
            out.append("--disable-warnings")
        elif tok in ("--disable-builtins", "-disable-builtins"):
            out.append("--disable-builtins")
        elif tok.startswith(("--ignore-deprecated=", "-ignore-deprecated=")):
            out.append("--ignore-deprecated=" + tok.split("=", 1)[1])
        elif tok in ("--ignore-deprecated", "-ignore-deprecated") and i + 1 < len(tokens):
            out.append(f"--ignore-deprecated={tokens[i + 1]}")
            i += 1
        elif tok.startswith(("--max-notes-per-diagnostic=", "-max-notes-per-diagnostic=")):
            out.append("--max-notes-per-diagnostic=" + tok.split("=", 1)[1])
        elif tok in ("--max-notes-per-diagnostic", "-max-notes-per-diagnostic") and i + 1 < len(tokens):
            out.append(f"--max-notes-per-diagnostic={tokens[i + 1]}")
            i += 1
        elif tok.startswith(("--max-expr-nesting-depth=", "-max-expr-nesting-depth=")):
            out.append("--max-expr-nesting-depth=" + tok.split("=", 1)[1])
        elif tok in ("--max-expr-nesting-depth", "-max-expr-nesting-depth") and i + 1 < len(tokens):
            out.append(f"--max-expr-nesting-depth={tokens[i + 1]}")
            i += 1
        i += 1

    if werror is True:
        out.append("--warnings-as-errors")
    elif werror is False:
        out.append("-Wno-error")
    return out


def _select_primary_run(entry: dict[str, Any]) -> dict[str, Any] | None:
    runs = entry.get("runs") or []
    for r in runs:
        if r.get("tool") == "parse-mojo-isolated" and not r.get("is_chained_setup"):
            return r
    return runs[0] if runs else None


def _run_checker_once(
    cmd: list[str],
    test_id: str,
    cls: str,
    test_path: Path,
    timeout: float,
) -> tuple[int, list[dict[str, Any]], dict[str, Any] | None]:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return (
            -1,
            [],
            {
                "id": test_id,
                "classification": cls,
                "status": "fail",
                "category": "checker_timeout",
                "details": {"timeout_s": timeout},
            },
        )
    except OSError as exc:
        return (
            -1,
            [],
            {
                "id": test_id,
                "classification": cls,
                "status": "fail",
                "category": "checker_crash",
                "details": {"error": str(exc)},
            },
        )
    if proc.returncode < 0:
        return (
            proc.returncode,
            [],
            {
                "id": test_id,
                "classification": cls,
                "status": "fail",
                "category": "checker_crash",
                "details": {"signal": -proc.returncode, "stderr": (proc.stderr or "")[:200]},
            },
        )
    ok_json, diags, err = parse_checker_json(proc.stdout, str(test_path))
    if not ok_json:
        return (
            proc.returncode,
            [],
            {
                "id": test_id,
                "classification": cls,
                "status": "fail",
                "category": "invalid_json",
                "details": {"error": err, "exit_code": proc.returncode, "stderr": (proc.stderr or "")[:200]},
            },
        )
    return (proc.returncode, diags, None)


def _build_base_cmd(
    entry: dict[str, Any],
    args: argparse.Namespace,
    suite_root: Path,
    run_flags: list[str],
    test_path: Path,
) -> list[str]:
    cmd = [args.bin, "--output-format", "json"]
    for inc in resolve_include_dirs(entry, suite_root):
        cmd.extend(["-I", inc])
    for d in entry.get("defines", []):
        cmd.extend(["-D", d])
    if entry.get("target"):
        cmd.extend(["--target", entry["target"]])
    cmd.extend(run_flags)
    cmd.extend(args.checker_flag)
    cmd.append(str(test_path))
    return cmd


def run_one_test(
    entry: dict[str, Any],
    args: argparse.Namespace,
    suite_root: Path,
) -> dict[str, Any]:
    test_id = entry["id"]
    test_path = resolve_test_path(entry, suite_root)
    cls = entry["classification"]
    if args.include_kgen_opt and entry.get("skip_reason") == "kgen_opt_verify_diagnostics":
        cls = "runnable_verify_diagnostics"
    if not test_path.is_file():
        return {
            "id": test_id,
            "classification": cls,
            "status": "fail",
            "category": "missing_file",
            "details": {"path": str(test_path)},
        }

    runs = [
        r
        for r in (entry.get("runs") or [])
        if r.get("tool") == "parse-mojo-isolated" and not r.get("is_chained_setup")
    ]
    # Execute distinct prefix-scoped RUN lines separately for multi-RUN FileCheck tests
    # (e.g. warning_policy.mojo, lsp/error_tolerance.mojo) while skipping diagnostic-format JSON
    # runs that are incompatible with Schema v1 parse_checker_json.
    if cls == "runnable_check_diagnostics" and len(runs) > 1:
        prefix_sets = {tuple(r.get("filecheck_prefixes") or ["CHECK"]) for r in runs}
        has_diag_fmt_json = any("--diagnostic-format json" in (r.get("raw") or "") or "--diagnostic-format=json" in (r.get("raw") or "") for r in runs)
        if len(prefix_sets) > 1 and not has_diag_fmt_json:
            all_checks = entry.get("check_diagnostics", [])
            combined_pos = 0
            combined_neg = 0
            combined_actual = 0
            best_fail_cat = "ok"
            best_fail_details: dict[str, Any] = {}
            run_results: list[dict[str, Any]] = []
            for ri, r in enumerate(runs):
                r_prefixes = set(r.get("filecheck_prefixes") or ["CHECK"])
                r_checks = [
                    c for c in all_checks if (c.get("prefix") or "CHECK") in r_prefixes
                ]
                r_flags = _extract_raw_run_flags(r.get("raw") or "", r.get("compiler_flags") or [])
                r_raw = (r.get("raw") or "")[:160]
                cmd = _build_base_cmd(entry, args, suite_root, r_flags, test_path)
                rc, r_diags, err_res = _run_checker_once(cmd, test_id, cls, test_path, args.timeout)
                if err_res is not None:
                    cat = err_res["category"]
                    details = dict(err_res.get("details", {}))
                    details["run_raw"] = r_raw
                    run_results.append(
                        {
                            "run_index": ri,
                            "status": "fail",
                            "category": cat,
                            "details": details,
                        }
                    )
                    if _pick_higher_priority_cat(best_fail_cat, cat):
                        best_fail_cat = cat
                        best_fail_details = details
                    continue
                passed, cat, details = match_check_diagnostics(
                    r_checks,
                    r_diags,
                    uses_not=bool(r.get("uses_not")),
                    exit_code=rc,
                )
                combined_pos += details.get("positive_checks", 0)
                combined_neg += details.get("negative_checks", 0)
                combined_actual = max(combined_actual, details.get("actual_count", 0))
                if not passed:
                    details = dict(details)
                    details["run_raw"] = r_raw
                    run_results.append(
                        {
                            "run_index": ri,
                            "status": "fail",
                            "category": cat,
                            "details": details,
                        }
                    )
                    if _pick_higher_priority_cat(best_fail_cat, cat):
                        best_fail_cat = cat
                        best_fail_details = details
                else:
                    run_results.append(
                        {
                            "run_index": ri,
                            "status": "pass",
                            "category": "ok",
                            "details": dict(details),
                        }
                    )
            if best_fail_cat != "ok":
                out_details = dict(best_fail_details)
                out_details["runs_executed"] = len(runs)
                out_details["run_results"] = run_results
                return {
                    "id": test_id,
                    "classification": cls,
                    "status": "fail",
                    "category": best_fail_cat,
                    "details": out_details,
                }
            return {
                "id": test_id,
                "classification": cls,
                "status": "pass",
                "category": "ok",
                "details": {
                    "positive_checks": combined_pos,
                    "negative_checks": combined_neg,
                    "actual_count": combined_actual,
                    "runs_executed": len(runs),
                    "run_results": run_results,
                },
            }

    primary_run = _select_primary_run(entry)
    raw_run = (primary_run.get("raw") or "") if primary_run else ""
    run_flags = _extract_raw_run_flags(raw_run, entry.get("compiler_flags", []))
    cmd = _build_base_cmd(entry, args, suite_root, run_flags, test_path)
    rc, diags, err_res = _run_checker_once(cmd, test_id, cls, test_path, args.timeout)
    if err_res is not None:
        return err_res

    errors = [d for d in diags if d["severity"] == "error"]
    if cls == "runnable_parse_ok":
        if rc == 0 and not errors:
            return {"id": test_id, "classification": cls, "status": "pass", "category": "ok", "details": {}}
        return {
            "id": test_id,
            "classification": cls,
            "status": "fail",
            "category": "parse_ok_rejected",
            "details": {
                "exit_code": rc,
                "errors": len(errors),
                "sample": [f"@{d['line']}:{d['col']}: {d['message'][:100]}" for d in errors[:3]],
            },
        }

    if cls == "runnable_expect_fail":
        if rc != 0 or errors:
            return {"id": test_id, "classification": cls, "status": "pass", "category": "ok", "details": {}}
        return {
            "id": test_id,
            "classification": cls,
            "status": "fail",
            "category": "expected_fail_accepted",
            "details": {"exit_code": rc, "errors": 0},
        }

    if cls == "runnable_verify_diagnostics":
        passed, cat, details = match_verify_diagnostics(
            entry.get("expected_diagnostics", []),
            diags,
            include_notes=not args.ignore_notes,
            target_file=str(test_path),
        )
        return {
            "id": test_id,
            "classification": cls,
            "status": "pass" if passed else "fail",
            "category": cat,
            "details": details,
        }

    if cls == "runnable_check_diagnostics":
        passed, cat, details = match_check_diagnostics(
            entry.get("check_diagnostics", []),
            diags,
            uses_not=bool(entry.get("uses_not")),
            exit_code=rc,
        )
        return {
            "id": test_id,
            "classification": cls,
            "status": "pass" if passed else "fail",
            "category": cat,
            "details": details,
        }

    return {
        "id": test_id,
        "classification": cls,
        "status": "skip",
        "category": entry.get("skip_reason") or "skipped",
        "details": {},
    }


# ===-----------------------------------------------------------------------===#
# Opt-in separate harnesses: `--split-input-file` and `--multi-file-temp-dir`
# ===-----------------------------------------------------------------------===#


def _resolve_run_include_dirs(
    raw_incs: list[str],
    test_dir: Path,
    subs: dict[str, str] | None = None,
) -> list[str]:
    """Resolve `include_dirs_raw` in exact left-to-right order."""
    out: list[str] = []
    for raw in raw_incs:
        val = raw
        if subs:
            for k, v in subs.items():
                val = val.replace(k, v)
        val = val.replace("%S", str(test_dir))
        if Path(val).is_dir():
            out.append(val)
    return out


def _split_segments(lines: list[str]) -> list[tuple[int, list[str]]]:
    """Split file lines on `lit_importer.SPLIT_SEP_RE`, returning `(start_line_1based, seg_lines)`."""
    segs: list[tuple[int, list[str]]] = []
    cur: list[str] = []
    cur_start = 1
    for idx0, line in enumerate(lines):
        if lit_importer.SPLIT_SEP_RE.match(line):
            segs.append((cur_start, cur))
            cur = []
            cur_start = idx0 + 2
        else:
            cur.append(line)
    if cur or not segs:
        segs.append((cur_start, cur))
    return segs


def _extract_expected_diagnostics_split(lines: list[str]) -> list[dict[str, Any]]:
    """Extract `expected-*` and `@expected-*` directives for a split segment."""
    out: list[dict[str, Any]] = []
    for idx0, line in enumerate(lines):
        pos = 0
        while True:
            m = SPLIT_EXPECTED_HEADER_RE.search(line, pos)
            if not m:
                break
            severity = m.group(1)
            is_regex = bool(m.group(2))
            mods = m.group(3) or ""
            open_pos = m.end() - 2
            extracted = lit_importer.extract_balanced_double_braces(line, open_pos)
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
                target_line = lit_importer.resolve_below_line(lines, idx0)
                loc_spec = "@below"
            elif "@above" in mods:
                target_line = lit_importer.resolve_above_line(lines, idx0)
                loc_spec = "@above"
            elif "@line" in mods:
                loc_spec = "@line"

            pattern = (
                lit_importer.filecheck_pattern_to_regex(raw_msg) if is_regex else raw_msg
            )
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


def _build_direct_cmd(
    args: argparse.Namespace,
    include_dirs: list[str],
    defines: list[str],
    target: str | None,
    run_flags: list[str],
    target_path: Path,
) -> list[str]:
    cmd = [args.bin, "--output-format", "json"]
    for inc in include_dirs:
        cmd.extend(["-I", inc])
    for d in defines:
        cmd.extend(["-D", d])
    if target:
        cmd.extend(["--target", target])
    cmd.extend(run_flags)
    cmd.extend(args.checker_flag)
    cmd.append(str(target_path))
    return cmd


def _is_runnable_split_run(r: dict[str, Any]) -> bool:
    if r.get("tool") != "parse-mojo-isolated":
        return False
    if r.get("is_chained_setup"):
        return False
    if r.get("uses_kgen_opt"):
        return False
    raw_incs = r.get("include_dirs_raw") or []
    if any("%t" in inc for inc in raw_incs):
        return False
    return True


def run_one_split_test(
    entry: dict[str, Any],
    args: argparse.Namespace,
    suite_root: Path,
) -> dict[str, Any]:
    test_id = entry["id"]
    test_path = resolve_test_path(entry, suite_root)
    if not test_path.is_file():
        return {
            "id": test_id,
            "mode": "skip_non_parser_tool",
            "status": "fail",
            "category": "missing_file",
            "segments_total": 0,
            "segments_pass": 0,
            "segments_fail": 0,
            "runs_executed": 0,
            "skipped_runs": 0,
            "segment_results": [],
        }

    lines = test_path.read_text(encoding="utf-8", errors="replace").splitlines()
    segments = _split_segments(lines)
    all_runs = entry.get("runs") or []
    runnable_runs = [r for r in all_runs if _is_runnable_split_run(r)]
    skipped_runs = len(all_runs) - len(runnable_runs)

    if not runnable_runs:
        return {
            "id": test_id,
            "mode": "skip_non_parser_tool",
            "status": "skip",
            "category": "skip_non_parser_tool",
            "segments_total": len(segments),
            "segments_pass": 0,
            "segments_fail": 0,
            "runs_executed": 0,
            "skipped_runs": skipped_runs,
            "segment_results": [],
        }

    has_verify = any(r.get("verify_diagnostics") for r in runnable_runs)
    has_diag_check = False
    for r in runnable_runs:
        if r.get("uses_filecheck") and not r.get("verify_diagnostics"):
            prefixes = set(r.get("filecheck_prefixes") or ["CHECK"])
            for _, seg_lines in segments:
                chks, _ = lit_importer.extract_check_assertions(seg_lines, prefixes)
                if chks:
                    has_diag_check = True
                    break
        if has_diag_check:
            break
    file_mode = (
        "verify_diagnostics"
        if has_verify
        else ("check_diagnostics" if has_diag_check else "parse_ok_only")
    )

    seg_passed_flags = [True] * len(segments)
    seg_results: list[dict[str, Any]] = []
    file_cat = "ok"
    runs_exec = 0
    run_had_infra_err: set[int] = set()
    filecheck_run_results: list[dict[str, Any]] = []

    def _record_seg_failure(
        seg_idx: int,
        cat: str,
        details: dict[str, Any],
        run_index: int | None = None,
        run_raw: str = "",
    ) -> None:
        nonlocal file_cat
        seg_passed_flags[seg_idx] = False
        seg = seg_results[seg_idx]
        seg["status"] = "fail"
        rec: dict[str, Any] = {
            "status": "fail",
            "category": cat,
            "details": details,
        }
        if run_index is not None:
            rec["run_index"] = run_index
        if run_raw:
            rec["run_raw"] = run_raw[:160]
        seg["run_results"].append(rec)
        if cat != "ok" and cat not in seg["failure_categories"]:
            seg["failure_categories"].append(cat)
        cur_seg_cat = str(seg.get("category") or "ok")
        if _pick_higher_priority_cat(cur_seg_cat, cat):
            seg["category"] = cat
            seg["details"] = details
        if _pick_higher_priority_cat(file_cat, cat):
            file_cat = cat

    for seg_idx, (start_line, seg_lines) in enumerate(segments):
        seg_text = "\n".join(seg_lines) + ("\n" if seg_lines else "")
        seg_results.append(
            {
                "segment": seg_idx,
                "start_line": start_line,
                "status": "pass",
                "category": "ok",
                "details": {},
                "run_results": [],
                "failure_categories": [],
            }
        )
        with tempfile.TemporaryDirectory(prefix="mo_lit_split_") as tmp_s:
            seg_path = Path(tmp_s) / test_path.name
            seg_path.write_text(seg_text, encoding="utf-8")
            # Store per-run diagnostics for concatenated FileCheck runs below.
            seg_run_diags: dict[int, tuple[int, list[dict[str, Any]]]] = {}
            for ri, r in enumerate(runnable_runs):
                if r.get("verify_diagnostics"):
                    inc_dirs = _resolve_run_include_dirs(
                        r.get("include_dirs_raw") or [], test_path.parent
                    )
                    r_flags = _extract_raw_run_flags(
                        r.get("raw") or "", r.get("compiler_flags") or []
                    )
                    cmd = _build_direct_cmd(
                        args,
                        inc_dirs,
                        r.get("defines") or [],
                        r.get("target"),
                        r_flags,
                        seg_path,
                    )
                    rc, diags, err_res = _run_checker_once(
                        cmd, test_id, file_mode, seg_path, args.timeout
                    )
                    if err_res is not None:
                        run_had_infra_err.add(ri)
                        _record_seg_failure(
                            seg_idx,
                            err_res["category"],
                            err_res.get("details", {}),
                            run_index=ri,
                            run_raw=r.get("raw") or "",
                        )
                        continue
                    exp = _extract_expected_diagnostics_split(seg_lines)
                    ok, cat, details = match_verify_diagnostics(
                        exp,
                        diags,
                        include_notes=not args.ignore_notes,
                        target_file=str(seg_path),
                    )
                    if not ok:
                        _record_seg_failure(
                            seg_idx,
                            cat,
                            details,
                            run_index=ri,
                            run_raw=r.get("raw") or "",
                        )
                else:
                    inc_dirs = _resolve_run_include_dirs(
                        r.get("include_dirs_raw") or [], test_path.parent
                    )
                    r_flags = _extract_raw_run_flags(
                        r.get("raw") or "", r.get("compiler_flags") or []
                    )
                    cmd = _build_direct_cmd(
                        args,
                        inc_dirs,
                        r.get("defines") or [],
                        r.get("target"),
                        r_flags,
                        seg_path,
                    )
                    rc, diags, err_res = _run_checker_once(
                        cmd, test_id, file_mode, seg_path, args.timeout
                    )
                    if err_res is not None:
                        run_had_infra_err.add(ri)
                        _record_seg_failure(
                            seg_idx,
                            err_res["category"],
                            err_res.get("details", {}),
                            run_index=ri,
                            run_raw=r.get("raw") or "",
                        )
                        continue
                    seg_run_diags[ri] = (rc, diags)
                    # For parse_ok_only runs, verify exit code 0 and zero errors per segment.
                    prefixes = set(r.get("filecheck_prefixes") or ["CHECK"])
                    has_run_diag_chks = False
                    if r.get("uses_filecheck"):
                        for _, sl in segments:
                            chks_r, _ = lit_importer.extract_check_assertions(
                                sl, prefixes
                            )
                            if chks_r:
                                has_run_diag_chks = True
                                break
                    if not has_run_diag_chks:
                        errors = [d for d in diags if d["severity"] == "error"]
                        if rc != 0 or errors:
                            _record_seg_failure(
                                seg_idx,
                                "parse_ok_rejected",
                                {
                                    "exit_code": rc,
                                    "errors": len(errors),
                                    "sample": [
                                        f"@{d['line']}:{d['col']}: {d['message'][:100]}"
                                        for d in errors[:3]
                                    ],
                                },
                                run_index=ri,
                                run_raw=r.get("raw") or "",
                            )
            #Stash non-verify results on seg_results temporarily via dict
            seg_results[seg_idx]["_run_diags"] = seg_run_diags  # type: ignore[assignment]

    # Run concatenated FileCheck diagnostic assertions per non-verify diagnostic RUN
    # so CHECK-NOT / NONOTE-NOT applies across all segments.
    for ri, r in enumerate(runnable_runs):
        runs_exec += 1
        if r.get("verify_diagnostics") or not r.get("uses_filecheck"):
            continue
        prefixes = set(r.get("filecheck_prefixes") or ["CHECK"])
        concat_checks: list[dict[str, Any]] = []
        concat_diags: list[dict[str, Any]] = []
        any_rc = 0
        source_offset = 0
        for seg_idx, (_, seg_lines) in enumerate(segments):
            chks_s, _ = lit_importer.extract_check_assertions(seg_lines, prefixes)
            for c in chks_s:
                c_copy = dict(c)
                if c_copy.get("source_line") is not None:
                    c_copy["source_line"] = int(c_copy["source_line"]) + source_offset
                concat_checks.append(c_copy)
            source_offset += len(seg_lines) + 1
            rd = seg_results[seg_idx].get("_run_diags", {}).get(ri)  # type: ignore[union-attr]
            if rd is not None:
                rc_s, diags_s = rd
                if rc_s != 0:
                    any_rc = rc_s
                concat_diags.extend(diags_s)
        if not concat_checks:
            continue
        if ri in run_had_infra_err:
            filecheck_run_results.append(
                {
                    "run_index": ri,
                    "run_raw": (r.get("raw") or "")[:160],
                    "status": "skip",
                    "category": "skipped_due_to_infra_error",
                    "details": {
                        "reason": "skipped concatenated FileCheck after segment infra error"
                    },
                }
            )
            continue
        ok, cat, details = match_check_diagnostics(
            concat_checks,
            concat_diags,
            uses_not=bool(r.get("uses_not")),
            exit_code=any_rc,
        )
        filecheck_run_results.append(
            {
                "run_index": ri,
                "run_raw": (r.get("raw") or "")[:160],
                "status": "pass" if ok else "fail",
                "category": "ok" if ok else cat,
                "details": details,
            }
        )
        if not ok:
            if _pick_higher_priority_cat(file_cat, cat):
                file_cat = cat
            for seg_idx in range(len(segments)):
                if seg_passed_flags[seg_idx]:
                    _record_seg_failure(
                        seg_idx,
                        cat,
                        details,
                        run_index=ri,
                        run_raw=r.get("raw") or "",
                    )
                    break

    for sr in seg_results:
        sr.pop("_run_diags", None)

    segs_pass = sum(1 for ok in seg_passed_flags if ok)
    segs_fail = len(segments) - segs_pass
    file_ok = segs_fail == 0 and file_cat == "ok"
    return {
        "id": test_id,
        "mode": file_mode,
        "status": "pass" if file_ok else "fail",
        "category": "ok" if file_ok else file_cat,
        "segments_total": len(segments),
        "segments_pass": segs_pass,
        "segments_fail": segs_fail,
        "runs_executed": runs_exec,
        "skipped_runs": skipped_runs,
        "filecheck_run_results": filecheck_run_results,
        "segment_results": seg_results,
    }


def _split_chained_commands(raw: str) -> list[str]:
    """Split a shell setup command on `&&` or `;` outside quotes."""
    parts: list[str] = []
    cur: list[str] = []
    quote: str | None = None
    i = 0
    n = len(raw)
    while i < n:
        ch = raw[i]
        if quote:
            cur.append(ch)
            if ch == quote and (i == 0 or raw[i - 1] != "\\"):
                quote = None
            i += 1
        else:
            if ch in ("'", '"'):
                quote = ch
                cur.append(ch)
                i += 1
            elif ch == "&" and i + 1 < n and raw[i + 1] == "&":
                seg = "".join(cur).strip()
                if seg:
                    parts.append(seg)
                cur = []
                i += 2
            elif ch == ";":
                seg = "".join(cur).strip()
                if seg:
                    parts.append(seg)
                cur = []
                i += 1
            else:
                cur.append(ch)
                i += 1
    seg = "".join(cur).strip()
    if seg:
        parts.append(seg)
    return parts


def _parse_redirection(cmd: str) -> tuple[str, str | None, str | None]:
    """Split trailing `>` or `>>` redirection outside quotes."""
    quote: str | None = None
    i = 0
    n = len(cmd)
    while i < n:
        ch = cmd[i]
        if quote:
            if ch == quote and (i == 0 or cmd[i - 1] != "\\"):
                quote = None
            i += 1
        else:
            if ch in ("'", '"'):
                quote = ch
                i += 1
            elif ch == ">":
                if i + 1 < n and cmd[i + 1] == ">":
                    return (cmd[:i].strip(), ">>", cmd[i + 2 :].strip())
                return (cmd[:i].strip(), ">", cmd[i + 1 :].strip())
            else:
                i += 1
    return (cmd.strip(), None, None)


def _assert_in_tmpdir(p: Path, tmpdir_real: Path, *, follow_leaf: bool = False) -> Path:
    """Enforce strict `tmpdir` confinement without lexical `..` bypasses or symlink escapes.

    - `follow_leaf=True` (write/create targets: `echo >`/`>>`, `cp` dst, `touch`, `mkdir`):
      rejects `..` leaf, rejects leaf symlinks (no symlink write-through), and resolves the
      full path via `os.path.realpath` to guard parent symlinks and `..` components.
    - `follow_leaf=False` (link-operating targets: `rm`, `ln -s` link path):
      rejects empty/`.`/`..` leaf names, resolves `p.parent` via `os.path.realpath`, and
      requires `parent_real / p.name` to stay strictly inside `tmpdir_real` (never equal to it).
    """
    if follow_leaf:
        if p.name in (".", ".."):
            raise ValueError(f"path uses disallowed traversal component: {p}")
        if p.is_symlink():
            raise ValueError(f"symlink write target rejected: {p}")
        resolved = Path(os.path.realpath(p))
        if resolved != tmpdir_real and not resolved.is_relative_to(tmpdir_real):
            raise ValueError(f"path escapes tmpdir: {p} -> {resolved}")
        return resolved
    if p.name in ("", ".", ".."):
        raise ValueError(f"path uses disallowed leaf component: {p}")
    parent_real = Path(os.path.realpath(p.parent))
    if parent_real != tmpdir_real and not parent_real.is_relative_to(tmpdir_real):
        raise ValueError(f"path escapes tmpdir: {p} -> {parent_real / p.name}")
    resolved = parent_real / p.name
    if resolved == tmpdir_real or not resolved.is_relative_to(tmpdir_real):
        raise ValueError(f"path escapes or targets tmpdir root: {p} -> {resolved}")
    return resolved


def _subst_tokens(tokens: list[str], subs: dict[str, str]) -> list[str]:
    out: list[str] = []
    for tok in tokens:
        v = tok
        for k, r in subs.items():
            v = v.replace(k, r)
        out.append(v)
    return out


def _assert_copytree_dst_no_symlink_overlap(src_p: Path, dst_p: Path, tmpdir_real: Path) -> None:
    """Reject copying over any existing symlink inside `dst_p`."""
    if not dst_p.exists():
        return
    for root, dirs, files in os.walk(src_p, followlinks=False):
        rel = Path(root).relative_to(src_p)
        for name in dirs + files:
            target = dst_p / rel / name
            if target.is_symlink():
                raise ValueError(f"cp -r destination contains symlink: {target}")
            if target.exists():
                real_t = Path(os.path.realpath(target))
                if real_t != tmpdir_real and not real_t.is_relative_to(tmpdir_real):
                    raise ValueError(f"cp -r destination escapes tmpdir: {target} -> {real_t}")


def _exec_safe_setup_commands(
    setup_raw_lines: list[str],
    tmpdir: Path,
    test_path: Path,
    subs: dict[str, str],
) -> tuple[bool, str, str]:
    """Pure-Python allowlisted emulator for multi-file lit setup (NO `shell=True`)."""
    tmpdir_real = Path(os.path.realpath(tmpdir))
    test_dir_real = Path(os.path.realpath(test_path.parent))
    for raw_line in setup_raw_lines:
        # Stop if a setup line chains into `parse-mojo-isolated`.
        for subcmd in _split_chained_commands(raw_line):
            if "%parse-mojo-isolated" in subcmd:
                continue
            cmd_part, redir_op, redir_target_raw = _parse_redirection(subcmd)
            if not cmd_part:
                continue
            try:
                toks = _subst_tokens(shlex.split(cmd_part), subs)
            except ValueError as exc:
                return (False, "setup_failed", f"shlex error: {exc}")
            if not toks:
                continue
            verb = toks[0]
            args = toks[1:]
            redir_path: Path | None = None
            if redir_op is not None:
                if not redir_target_raw:
                    return (False, "setup_failed", f"empty redirection target in: {subcmd}")
                try:
                    rtoks = _subst_tokens(shlex.split(redir_target_raw), subs)
                except ValueError as exc:
                    return (False, "setup_failed", f"shlex error: {exc}")
                if len(rtoks) != 1:
                    return (False, "setup_failed", f"invalid redirection target: {redir_target_raw}")
                try:
                    redir_path = _assert_in_tmpdir(Path(rtoks[0]), tmpdir_real, follow_leaf=True)
                except ValueError as exc:
                    return (False, "setup_failed", str(exc))
            try:
                if verb == "rm":
                    recursive = False
                    force = False
                    targets: list[str] = []
                    for a in args:
                        if a.startswith("-") and a != "-":
                            for ch in a[1:]:
                                if ch == "r" or ch == "R":
                                    recursive = True
                                elif ch == "f":
                                    force = True
                                else:
                                    return (False, "unsupported_setup_cmd", f"rm flag -{ch}")
                        else:
                            targets.append(a)
                    for t in targets:
                        tp = _assert_in_tmpdir(Path(t), tmpdir_real, follow_leaf=False)
                        if tp.is_symlink() or tp.is_file():
                            tp.unlink()
                        elif tp.is_dir():
                            if not recursive:
                                return (False, "setup_failed", f"rm dir without -r: {tp}")
                            shutil.rmtree(tp)
                        elif not force:
                            return (False, "setup_failed", f"rm missing: {tp}")
                elif verb == "mkdir":
                    parents = False
                    targets = []
                    for a in args:
                        if a == "-p":
                            parents = True
                        elif a.startswith("-"):
                            return (False, "unsupported_setup_cmd", f"mkdir flag {a}")
                        else:
                            targets.append(a)
                    for t in targets:
                        tp = _assert_in_tmpdir(Path(t), tmpdir_real, follow_leaf=True)
                        tp.mkdir(parents=parents, exist_ok=parents)
                elif verb == "echo":
                    if redir_op not in (">", ">>") or redir_path is None:
                        return (False, "unsupported_setup_cmd", f"echo without redirect: {subcmd}")
                    mode = "w" if redir_op == ">" else "a"
                    with open(redir_path, mode, encoding="utf-8") as fh:
                        fh.write(" ".join(args) + "\n")
                elif verb == "cp":
                    recursive = False
                    paths: list[str] = []
                    for a in args:
                        if a in ("-r", "-R"):
                            recursive = True
                        elif a.startswith("-"):
                            return (False, "unsupported_setup_cmd", f"cp flag {a}")
                        else:
                            paths.append(a)
                    if len(paths) != 2:
                        return (False, "setup_failed", f"cp expected 2 paths: {subcmd}")
                    src_p = Path(os.path.realpath(paths[0]))
                    if not (
                        src_p.is_relative_to(tmpdir_real)
                        or src_p.is_relative_to(test_dir_real)
                    ):
                        return (False, "setup_failed", f"cp source outside tmpdir/testdir: {src_p}")
                    dst_p = _assert_in_tmpdir(Path(paths[1]), tmpdir_real, follow_leaf=True)
                    if src_p.is_dir():
                        if not recursive:
                            return (False, "setup_failed", f"cp dir without -r: {src_p}")
                        _assert_copytree_dst_no_symlink_overlap(src_p, dst_p, tmpdir_real)
                        shutil.copytree(src_p, dst_p, dirs_exist_ok=True, symlinks=True)
                    else:
                        dst_target = dst_p
                        if dst_p.is_dir():
                            dst_target = _assert_in_tmpdir(
                                dst_p / src_p.name, tmpdir_real, follow_leaf=True
                            )
                        shutil.copy2(src_p, dst_target)
                elif verb == "touch":
                    if not args:
                        return (False, "setup_failed", "touch missing operand")
                    for a in args:
                        if a.startswith("-"):
                            return (False, "unsupported_setup_cmd", f"touch flag {a}")
                        tp = _assert_in_tmpdir(Path(a), tmpdir_real, follow_leaf=True)
                        tp.touch(exist_ok=True)
                elif verb == "ln":
                    if len(args) != 3 or args[0] != "-s":
                        return (False, "unsupported_setup_cmd", f"ln form unsupported: {subcmd}")
                    link_target = args[1]
                    link_path = _assert_in_tmpdir(Path(args[2]), tmpdir_real, follow_leaf=False)
                    if link_path.exists() or link_path.is_symlink():
                        link_path.unlink()
                    os.symlink(link_target, link_path)
                else:
                    return (False, "unsupported_setup_cmd", f"command not allowlisted: {verb}")
            except (OSError, ValueError) as exc:
                return (False, "setup_failed", f"{verb}: {exc}")
    return (True, "ok", "")


def run_one_multi_file_test(
    entry: dict[str, Any],
    args: argparse.Namespace,
    suite_root: Path,
) -> dict[str, Any]:
    test_id = entry["id"]
    test_path = resolve_test_path(entry, suite_root)
    if not test_path.is_file():
        return {
            "id": test_id,
            "status": "fail",
            "category": "missing_file",
            "runs_executed": 0,
            "runs_pass": 0,
            "runs_fail": 0,
            "run_results": [],
        }

    all_runs = entry.get("runs") or []
    setup_lines = [
        r.get("raw") or ""
        for r in all_runs
        if r.get("tool") != "parse-mojo-isolated" or r.get("is_chained_setup")
    ]
    checker_runs = [
        r
        for r in all_runs
        if r.get("tool") == "parse-mojo-isolated" and not r.get("is_chained_setup")
    ]

    tmpdir = Path(tempfile.mkdtemp(prefix=_SAFE_MULTI_FILE_SUBDIR_PREFIX))
    try:
        subs = {
            "%t.dir": str(tmpdir / "t.dir"),
            "%t": str(tmpdir / "t"),
            "%S": str(test_path.parent),
            "%s": str(test_path),
        }
        ok_setup, setup_cat, setup_err = _exec_safe_setup_commands(
            setup_lines, tmpdir, test_path, subs
        )
        if not ok_setup:
            return {
                "id": test_id,
                "status": "fail",
                "category": setup_cat,
                "runs_executed": 0,
                "runs_pass": 0,
                "runs_fail": len(checker_runs) or 1,
                "run_results": [
                    {
                        "run_index": 0,
                        "include_dirs": [],
                        "status": "fail",
                        "category": setup_cat,
                        "details": {"error": setup_err},
                    }
                ],
            }

        run_results: list[dict[str, Any]] = []
        runs_pass = 0
        runs_fail = 0
        file_cat = "ok"
        for ri, r in enumerate(checker_runs):
            inc_dirs = _resolve_run_include_dirs(
                r.get("include_dirs_raw") or [], test_path.parent, subs=subs
            )
            r_flags = _extract_raw_run_flags(
                r.get("raw") or "", r.get("compiler_flags") or []
            )
            cmd = _build_direct_cmd(
                args,
                inc_dirs,
                r.get("defines") or [],
                r.get("target"),
                r_flags,
                test_path,
            )
            rc, diags, err_res = _run_checker_once(
                cmd, test_id, "multi_file_temp_dir", test_path, args.timeout
            )
            if err_res is not None:
                runs_fail += 1
                cat = err_res["category"]
                if _pick_higher_priority_cat(file_cat, cat):
                    file_cat = cat
                run_results.append(
                    {
                        "run_index": ri,
                        "include_dirs": inc_dirs,
                        "status": "fail",
                        "category": cat,
                        "details": err_res.get("details", {}),
                    }
                )
                continue
            if r.get("verify_diagnostics"):
                ok, cat, details = match_verify_diagnostics(
                    entry.get("expected_diagnostics", []),
                    diags,
                    include_notes=not args.ignore_notes,
                    target_file=str(test_path),
                )
            else:
                errors = [d for d in diags if d["severity"] == "error"]
                ok = rc == 0 and not errors
                cat = "ok" if ok else "parse_ok_rejected"
                details = (
                    {}
                    if ok
                    else {
                        "exit_code": rc,
                        "errors": len(errors),
                        "sample": [
                            f"@{d['line']}:{d['col']}: {d['message'][:100]}"
                            for d in errors[:3]
                        ],
                    }
                )
            if ok:
                runs_pass += 1
            else:
                runs_fail += 1
                if _pick_higher_priority_cat(file_cat, cat):
                    file_cat = cat
            run_results.append(
                {
                    "run_index": ri,
                    "include_dirs": inc_dirs,
                    "status": "pass" if ok else "fail",
                    "category": cat,
                    "details": details,
                }
            )
        file_ok = runs_fail == 0 and len(checker_runs) > 0
        return {
            "id": test_id,
            "status": "pass" if file_ok else "fail",
            "category": "ok" if file_ok else (file_cat if file_cat != "ok" else "no_runnable_runs"),
            "runs_executed": len(checker_runs),
            "runs_pass": runs_pass,
            "runs_fail": runs_fail,
            "run_results": run_results,
        }
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def _run_split_suite(
    args: argparse.Namespace,
    manifest_path: Path,
    all_tests: list[dict[str, Any]],
    suite_root: Path,
    flt: re.Pattern[str] | None,
) -> int:
    to_run = [
        t
        for t in all_tests
        if t.get("skip_reason") == "split_input_file" and (not flt or flt.search(t["id"]))
    ]
    if args.limit > 0:
        to_run = to_run[: args.limit]
    t0 = time.monotonic()
    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        futs = [pool.submit(run_one_split_test, t, args, suite_root) for t in to_run]
        for fut in as_completed(futs):
            results.append(fut.result())
    results.sort(key=lambda r: r["id"])
    wall_time_s = round(time.monotonic() - t0, 3)
    divisor = 1024.0 * 1024.0 if sys.platform == "darwin" else 1024.0
    peak_rss_mib = round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / divisor, 2)

    files_pass = sum(1 for r in results if r["status"] == "pass")
    files_fail = sum(1 for r in results if r["status"] == "fail")
    files_skip = sum(1 for r in results if r["status"] == "skip")
    files_exec = files_pass + files_fail
    segs_total = sum(r["segments_total"] for r in results)
    segs_pass = sum(r["segments_pass"] for r in results)
    segs_fail = sum(r["segments_fail"] for r in results)
    segs_skip = sum(r["segments_total"] for r in results if r["status"] == "skip")
    segs_exec = segs_pass + segs_fail

    by_mode: dict[str, dict[str, int]] = {}
    for r in results:
        slot = by_mode.setdefault(
            r["mode"], {"files_pass": 0, "files_fail": 0, "segs_pass": 0, "segs_fail": 0}
        )
        if r["status"] == "pass":
            slot["files_pass"] += 1
        elif r["status"] == "fail":
            slot["files_fail"] += 1
        slot["segs_pass"] += r["segments_pass"]
        slot["segs_fail"] += r["segments_fail"]

    fail_cats = Counter(r["category"] for r in results if r["status"] == "fail")
    skip_reasons = Counter(r["category"] for r in results if r["status"] == "skip")
    summary = {
        "schema_version": 1,
        "mode": "split_input_file",
        "manifest": str(manifest_path),
        "checker_bin": args.bin,
        "total_split_files": len(results),
        "files_executed": files_exec,
        "files_pass": files_pass,
        "files_fail": files_fail,
        "files_skip": files_skip,
        "file_pass_rate": round(files_pass / files_exec, 6) if files_exec else 0.0,
        "segments_total": segs_total,
        "segments_executed": segs_exec,
        "segments_pass": segs_pass,
        "segments_fail": segs_fail,
        "segments_skip": segs_skip,
        "segment_pass_rate": round(segs_pass / segs_exec, 6) if segs_exec else 0.0,
        "by_mode": dict(sorted(by_mode.items())),
        "failure_categories": dict(fail_cats.most_common()),
        "skip_reasons": dict(skip_reasons.most_common()),
        "wall_time_s": wall_time_s,
        "peak_rss_mib": peak_rss_mib,
    }
    print(
        f"mode=split_input_file total_split_files={len(results)} files_executed={files_exec} "
        f"files_pass={files_pass} files_fail={files_fail} files_skip={files_skip} "
        f"file_pass_rate={summary['file_pass_rate']:.4f} "
        f"segments_total={segs_total} segments_executed={segs_exec} "
        f"segments_pass={segs_pass} segments_fail={segs_fail} segments_skip={segs_skip} "
        f"segment_pass_rate={summary['segment_pass_rate']:.4f} "
        f"wall={wall_time_s}s peak_rss={peak_rss_mib}MiB\n"
        f"by_mode={summary['by_mode']}\n"
        f"failure_categories={summary['failure_categories']}\n"
        f"skip_reasons={summary['skip_reasons']}"
    )
    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps({"summary": summary, "results": results}, indent=2),
            encoding="utf-8",
        )
    return 0


def _run_multi_file_suite(
    args: argparse.Namespace,
    manifest_path: Path,
    all_tests: list[dict[str, Any]],
    suite_root: Path,
    flt: re.Pattern[str] | None,
) -> int:
    to_run = [
        t
        for t in all_tests
        if t.get("skip_reason") == "multi_file_temp_dir" and (not flt or flt.search(t["id"]))
    ]
    if args.limit > 0:
        to_run = to_run[: args.limit]
    t0 = time.monotonic()
    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        futs = [pool.submit(run_one_multi_file_test, t, args, suite_root) for t in to_run]
        for fut in as_completed(futs):
            results.append(fut.result())
    results.sort(key=lambda r: r["id"])
    wall_time_s = round(time.monotonic() - t0, 3)
    divisor = 1024.0 * 1024.0 if sys.platform == "darwin" else 1024.0
    peak_rss_mib = round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / divisor, 2)

    files_pass = sum(1 for r in results if r["status"] == "pass")
    files_fail = sum(1 for r in results if r["status"] == "fail")
    files_skip = sum(1 for r in results if r["status"] == "skip")
    files_exec = files_pass + files_fail
    runs_exec = sum(r["runs_executed"] for r in results)
    runs_pass = sum(r["runs_pass"] for r in results)
    runs_fail = sum(r["runs_fail"] for r in results)
    fail_cats = Counter(r["category"] for r in results if r["status"] == "fail")
    skip_reasons = Counter(r["category"] for r in results if r["status"] == "skip")
    summary = {
        "schema_version": 1,
        "mode": "multi_file_temp_dir",
        "manifest": str(manifest_path),
        "checker_bin": args.bin,
        "total_multi_file_tests": len(results),
        "files_executed": files_exec,
        "files_pass": files_pass,
        "files_fail": files_fail,
        "files_skip": files_skip,
        "file_pass_rate": round(files_pass / files_exec, 6) if files_exec else 0.0,
        "runs_executed": runs_exec,
        "runs_pass": runs_pass,
        "runs_fail": runs_fail,
        "failure_categories": dict(fail_cats.most_common()),
        "skip_reasons": dict(skip_reasons.most_common()),
        "wall_time_s": wall_time_s,
        "peak_rss_mib": peak_rss_mib,
    }
    print(
        f"mode=multi_file_temp_dir total_multi_file_tests={len(results)} "
        f"files_executed={files_exec} files_pass={files_pass} files_fail={files_fail} "
        f"files_skip={files_skip} file_pass_rate={summary['file_pass_rate']:.4f} "
        f"runs_executed={runs_exec} runs_pass={runs_pass} runs_fail={runs_fail} "
        f"wall={wall_time_s}s peak_rss={peak_rss_mib}MiB\n"
        f"failure_categories={summary['failure_categories']}\n"
        f"skip_reasons={summary['skip_reasons']}"
    )
    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps({"summary": summary, "results": results}, indent=2),
            encoding="utf-8",
        )
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run lit_manifest.json against mo-check.")
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST, help="Path to lit_manifest.json")
    parser.add_argument("--bin", default=DEFAULT_CHECKER_BIN, help="Path to checker binary")
    parser.add_argument(
        "--modular-dir",
        default=DEFAULT_MODULAR_DIR,
        help="Modular repo root fallback (env MO_V4_MODULAR_DIR)",
    )
    parser.add_argument("--category", action="append", default=[], help="Only run classification(s)")
    parser.add_argument("--filter", default="", help="Regex/substring filter on test id")
    parser.add_argument("--include-kgen-opt", action="store_true", help="Also run kgen-opt verify tests")
    parser.add_argument(
        "--split-input-file",
        action="store_true",
        help="Run skipped split_input_file tests in a separate report",
    )
    parser.add_argument(
        "--multi-file-temp-dir",
        action="store_true",
        help="Run skipped multi_file_temp_dir tests in a separate report",
    )
    parser.add_argument("--ignore-notes", action="store_true", help="Ignore note diagnostics in verify mode")
    parser.add_argument("--checker-flag", action="append", default=[], help="Extra flag for checker")
    parser.add_argument("--timeout", type=float, default=30.0, help="Per-test timeout (seconds)")
    parser.add_argument("--limit", type=int, default=0, help="Limit number of runnable tests (0 = all)")
    parser.add_argument(
        "-j",
        "--jobs",
        type=int,
        default=min(8, os.cpu_count() or 1),
        help="Parallel worker threads",
    )
    parser.add_argument("--json-out", default="", help="Write JSON report to path")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.split_input_file and args.multi_file_temp_dir:
        print(
            "error: --split-input-file and --multi-file-temp-dir are mutually exclusive",
            file=sys.stderr,
        )
        return 2
    manifest_path = Path(args.manifest)
    if not manifest_path.is_file():
        print(f"error: manifest not found: {manifest_path}", file=sys.stderr)
        return 2
    if not Path(args.bin).is_file():
        print(f"error: checker binary not found: {args.bin}", file=sys.stderr)
        return 2

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    source_dir = Path(manifest.get("source_dir", ""))
    suite_root = (
        source_dir
        if source_dir.is_dir()
        else Path(args.modular_dir) / "Mojo" / "test" / "mojo-parser"
    )

    all_tests: list[dict[str, Any]] = manifest.get("tests", [])
    flt = re.compile(args.filter) if args.filter else None
    if args.split_input_file:
        return _run_split_suite(args, manifest_path, all_tests, suite_root, flt)
    if args.multi_file_temp_dir:
        return _run_multi_file_suite(args, manifest_path, all_tests, suite_root, flt)
    allowed_cats = set(args.category)

    to_run: list[dict[str, Any]] = []
    skipped_reasons: Counter[str] = Counter()
    for t in all_tests:
        if flt and not flt.search(t["id"]):
            continue
        is_kgen = args.include_kgen_opt and t.get("skip_reason") == "kgen_opt_verify_diagnostics"
        if not t.get("runnable") and not is_kgen:
            skipped_reasons[t.get("skip_reason") or "skipped"] += 1
            continue
        effective_cls = "runnable_verify_diagnostics" if is_kgen else t["classification"]
        if allowed_cats and effective_cls not in allowed_cats:
            skipped_reasons["filtered_category"] += 1
            continue
        to_run.append(t)

    if args.limit > 0:
        if len(to_run) > args.limit:
            skipped_reasons["limited"] += len(to_run) - args.limit
        to_run = to_run[: args.limit]

    t0 = time.monotonic()
    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        futs = [pool.submit(run_one_test, t, args, suite_root) for t in to_run]
        for fut in as_completed(futs):
            results.append(fut.result())
    results.sort(key=lambda r: r["id"])
    wall_time_s = round(time.monotonic() - t0, 3)
    divisor = 1024.0 * 1024.0 if sys.platform == "darwin" else 1024.0
    peak_rss_mib = round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / divisor, 2)

    passed = sum(1 for r in results if r["status"] == "pass")
    failed = sum(1 for r in results if r["status"] == "fail")
    skipped = sum(skipped_reasons.values())
    fail_categories = Counter(r["category"] for r in results if r["status"] == "fail")

    by_class: dict[str, dict[str, int]] = {}
    for r in results:
        slot = by_class.setdefault(r["classification"], {"pass": 0, "fail": 0})
        if r["status"] == "pass":
            slot["pass"] += 1
        elif r["status"] == "fail":
            slot["fail"] += 1

    summary = {
        "schema_version": 1,
        "manifest": str(manifest_path),
        "checker_bin": args.bin,
        "total_manifest_tests": len(all_tests),
        "executed": len(results),
        "pass": passed,
        "fail": failed,
        "skip": skipped,
        "pass_rate": round(passed / len(results), 6) if results else 0.0,
        "by_classification": dict(sorted(by_class.items())),
        "failure_categories": dict(fail_categories.most_common()),
        "skip_reasons": dict(skipped_reasons.most_common()),
        "wall_time_s": wall_time_s,
        "peak_rss_mib": peak_rss_mib,
    }

    print(
        f"executed={len(results)} pass={passed} fail={failed} skip={skipped} "
        f"pass_rate={summary['pass_rate']:.4f} wall={wall_time_s}s peak_rss={peak_rss_mib}MiB\n"
        f"by_classification={summary['by_classification']}\n"
        f"failure_categories={summary['failure_categories']}\n"
        f"skip_reasons={summary['skip_reasons']}"
    )

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps({"summary": summary, "results": results}, indent=2),
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
