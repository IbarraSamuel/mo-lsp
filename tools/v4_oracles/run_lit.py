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
import subprocess
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODULAR_DIR = os.environ.get("MO_V4_MODULAR_DIR", "/home/antigravity/deps/modular")
DEFAULT_MANIFEST = str(REPO_ROOT / "tests" / "v4" / "conformance" / "lit_manifest.json")
DEFAULT_CHECKER_BIN = str(REPO_ROOT / "bin" / "mo-check")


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
) -> tuple[bool, str, dict[str, Any]]:
    """Match MLIR-style `expected-*` assertions against flattened checker diagnostics."""
    exp_items: list[dict[str, Any]] = []
    for e in expected:
        if not include_notes and e["severity"] == "note":
            continue
        count = max(1, int(e.get("count", 1)))
        for _ in range(count):
            exp_items.append(e)

    act_items = [d for d in actual if include_notes or d["severity"] != "note"]
    used = [False] * len(act_items)

    missing: list[dict[str, Any]] = []
    loc_only: list[dict[str, Any]] = []
    msg_only: list[dict[str, Any]] = []

    for e in exp_items:
        matched_idx = -1
        for i, d in enumerate(act_items):
            if used[i]:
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

    pos_checks = [c for c in checks if not c.get("negated")]
    neg_checks = [c for c in checks if c.get("negated")]

    unmatched_pos: list[str] = []
    violated_neg: list[str] = []
    used = [False] * len(actual)

    for c in pos_checks:
        found = -1
        for i, d in enumerate(actual):
            if used[i]:
                continue
            if d["severity"] != c["severity"]:
                continue
            if c.get("line") is not None and int(d["line"]) != int(c["line"]):
                continue
            if c.get("col") is not None and int(d["col"]) != int(c["col"]):
                continue
            if pattern_matches(c.get("pattern", ""), bool(c.get("is_regex")), d["message"]):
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


def run_one_test(
    entry: dict[str, Any],
    args: argparse.Namespace,
    suite_root: Path,
) -> dict[str, Any]:
    test_id = entry["id"]
    test_path = resolve_test_path(entry, suite_root)
    if not test_path.is_file():
        return {
            "id": test_id,
            "classification": entry["classification"],
            "status": "fail",
            "category": "missing_file",
            "details": {"path": str(test_path)},
        }

    cmd = [args.bin, "--output-format", "json"]
    for inc in resolve_include_dirs(entry, suite_root):
        cmd.extend(["-I", inc])
    for d in entry.get("defines", []):
        cmd.extend(["-D", d])
    if entry.get("target"):
        cmd.extend(["--target", entry["target"]])
    raw_flags = entry.get("compiler_flags", [])
    flags = set(raw_flags)
    if "-Werror" in flags and "-Wno-error" not in flags:
        cmd.append("--warnings-as-errors")
    for flag in raw_flags:
        if flag.startswith("--max-expr-nesting-depth="):
            cmd.append(flag)
    cmd.extend(args.checker_flag)
    cmd.append(str(test_path))

    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=args.timeout)
    except subprocess.TimeoutExpired:
        return {
            "id": test_id,
            "classification": entry["classification"],
            "status": "fail",
            "category": "checker_timeout",
            "details": {"timeout_s": args.timeout},
        }
    except OSError as exc:
        return {
            "id": test_id,
            "classification": entry["classification"],
            "status": "fail",
            "category": "checker_crash",
            "details": {"error": str(exc)},
        }

    if proc.returncode < 0:
        return {
            "id": test_id,
            "classification": entry["classification"],
            "status": "fail",
            "category": "checker_crash",
            "details": {"signal": -proc.returncode, "stderr": (proc.stderr or "")[:200]},
        }

    ok_json, diags, err = parse_checker_json(proc.stdout, str(test_path))
    if not ok_json:
        return {
            "id": test_id,
            "classification": entry["classification"],
            "status": "fail",
            "category": "invalid_json",
            "details": {"error": err, "exit_code": proc.returncode, "stderr": (proc.stderr or "")[:200]},
        }

    cls = entry["classification"]
    if args.include_kgen_opt and entry.get("skip_reason") == "kgen_opt_verify_diagnostics":
        cls = "runnable_verify_diagnostics"

    errors = [d for d in diags if d["severity"] == "error"]
    if cls == "runnable_parse_ok":
        if proc.returncode == 0 and not errors:
            return {"id": test_id, "classification": cls, "status": "pass", "category": "ok", "details": {}}
        return {
            "id": test_id,
            "classification": cls,
            "status": "fail",
            "category": "parse_ok_rejected",
            "details": {
                "exit_code": proc.returncode,
                "errors": len(errors),
                "sample": [f"@{d['line']}:{d['col']}: {d['message'][:100]}" for d in errors[:3]],
            },
        }

    if cls == "runnable_expect_fail":
        if proc.returncode != 0 or errors:
            return {"id": test_id, "classification": cls, "status": "pass", "category": "ok", "details": {}}
        return {
            "id": test_id,
            "classification": cls,
            "status": "fail",
            "category": "expected_fail_accepted",
            "details": {"exit_code": proc.returncode, "errors": 0},
        }

    if cls == "runnable_verify_diagnostics":
        passed, cat, details = match_verify_diagnostics(
            entry.get("expected_diagnostics", []),
            diags,
            include_notes=not args.ignore_notes,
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
            exit_code=proc.returncode,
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
