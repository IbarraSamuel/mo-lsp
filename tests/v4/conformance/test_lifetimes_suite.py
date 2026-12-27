#!/usr/bin/env python3
"""Negative-corpus conformance & recall runner for `mo_v4.lifetimes`.

Runs lifetime, exclusivity, origin, interior-invalidation, init/deinit, linear
type, access-contract, and match-exhaustiveness fixtures from:
  - `tests/v4/conformance/fixtures/lifetimes/t1_f15_*` (origin checks)
  - `tests/v4/conformance/fixtures/lifetimes/t1_f16_*` (exclusivity & interior origins)
  - `tests/v4/conformance/fixtures/lifetimes/t1_f17_*` (linear types, init/deinit, use-after-move, sum types)
  - `tests/v4/conformance/fixtures/lifetimes/t1_f18_01/03` (match exhaustiveness)
  - `$MODULAR_DIR/Mojo/test/mojo-parser/**` matching
    `lifetime|origin|exclusivity|match|uninit|move` (`mojo_parser_core`) plus
    extended ownership/destroy diagnostic tests (`mojo_parser_extended`)

Compares `--bin bin/mo-check` (`--output-format json`) against the cached
`mojo 1.3.0` oracle (`mojo build --emit llvm`) and computes exact recall:
  - exact `(line, col, severity)` match
  - `(line, severity)` match
  - `(line±1, severity)` match
  - diagnostic semantic-category/message match
  - file-level detection & positive-fixture false-positive count

Both `all_oracle` and `lifetime_oracle` (filtering out unrelated upstream HEAD
version-skew errors like unknown `abort` or `ErrorConversionTrait`) are tracked.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import dataclasses
import hashlib
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any


REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
DEFAULT_MODULAR_DIR = pathlib.Path("/home/antigravity/deps/modular")
DEFAULT_BIN = REPO_ROOT / "bin" / "mo-check"
DEFAULT_CACHE_DIR = pathlib.Path(
    os.environ.get("XDG_CACHE_HOME", str(pathlib.Path.home() / ".cache"))
) / "mo-lsp"
DEFAULT_CACHE_PATH = DEFAULT_CACHE_DIR / "v4_lifetimes_oracle_cache.json"

ALL_SUITES = (
    "tier1_f15",
    "tier1_f16",
    "tier1_f17",
    "tier1_f18",
    "mojo_parser_core",
    "mojo_parser_extended",
)

_CORE_PARSER_RE = re.compile(
    r"(lifetime|origin|exclusivity|match|uninit|move)", re.IGNORECASE
)
_EXTENDED_PARSER_RE = re.compile(
    r"(ownership|accesses|explicit_destroy|deinit_deprecation)", re.IGNORECASE
)

_MOJO_DIAG_RE = re.compile(
    r"^(?P<file>.+?):(?P<line>\d+):(?P<col>\d+):\s*"
    r"(?P<sev>error|warning|note):\s*(?P<msg>.*)$"
)
_EXPECTED_DIAG_RE = re.compile(
    r"#\s*expected-(?P<sev>error|warning)\s*(?:@(?P<off>[+-]?\d+))?\s*\{\{(?P<msg>.*?)\}\}"
)
_WORD_RE = re.compile(r"[a-z0-9_]+")
_STOPWORDS = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "into", "not", "cannot",
    "value", "values", "type", "argument", "passed", "call", "function", "struct",
    "self", "are", "was", "has", "have", "must", "does", "here", "line", "error",
    "warning", "use", "var", "def", "its", "can", "may", "but", "only", "when",
})

_CATEGORY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "exclusivity",
        re.compile(
            r"exclusiv|aliasing values passed|passed mutably.*passed|"
            r"mutably.*immutably|simultaneous.*borrow|mutable.*alias",
            re.IGNORECASE,
        ),
    ),
    (
        "interior",
        re.compile(
            r"interior (?:origin|reference)|invalidated interior|"
            r"origin was invalidated|cannot derive an interior",
            re.IGNORECASE,
        ),
    ),
    (
        "access-contract",
        re.compile(r"access contract|__accesses|does not permit (?:reading|mutating|taking)", re.IGNORECASE),
    ),
    (
        "linear",
        re.compile(
            r"explicitly destroyed|must be (?:explicitly )?destroyed|"
            r"not deinitable|cannot be implicitly destroyed|linear|"
            r"abandon|deinitable.*else|must close|must consume|"
            r"@explicit_destroy",
            re.IGNORECASE,
        ),
    ),
    (
        "init-deinit",
        re.compile(
            r"uninitialized|use before init|use after (?:move|destroy|transfer)|"
            r"already been (?:destroyed|moved|consumed|transferred)|"
            r"cannot be implicitly copied|not.*copyable|double.?deinit|"
            r"partially (?:initialized|moved)|destroyed out of the middle|"
            r"transfer|moved here|consumed",
            re.IGNORECASE,
        ),
    ),
    (
        "match",
        re.compile(
            r"'match'|exhaustiv|missing case|unreachable case|"
            r"at least one 'case'|pattern|guard|sum type|__enum|__union|"
            r"enum case|union case|is not a case of",
            re.IGNORECASE,
        ),
    ),
    (
        "origin",
        re.compile(
            r"origin|lifetime|escap(?:e|es|ing)|dangling|anyorigin|"
            r"mutability|immorigin|mutorigin|register.?passable|"
            r"capture.*origin|result slot.*origin",
            re.IGNORECASE,
        ),
    ),
)

_LIFETIME_CAT_SET = frozenset(name for name, _ in _CATEGORY_PATTERNS)


_DEPRECATION_ADV = (
    r"(?:now|soon|already|currently|recently|previously|since|"
    r"officially|formally|effectively|permanently|softly|tentatively)"
)
_DEPRECATION_RE = re.compile(
    rf"\b(?:"
    rf"(?:is|are|was|were)(?:\s+{_DEPRECATION_ADV}){{0,3}}\s+"
    rf"(?:(?:being|(?:going|scheduled|expected|planned|about)\s+to\s+be)(?:\s+{_DEPRECATION_ADV}){{0,3}}\s+)?"
    rf"(?:marked\s+(?:as\s+)?)?deprecated"
    rf"|(?:has|have|had)(?:\s+{_DEPRECATION_ADV}){{0,3}}\s+been(?:\s+{_DEPRECATION_ADV}){{0,3}}\s+"
    rf"(?:marked\s+(?:as\s+)?)?deprecated"
    rf"|(?:will|shall|may|might|should|would)(?:\s+{_DEPRECATION_ADV}){{0,3}}\s+be(?:\s+{_DEPRECATION_ADV}){{0,3}}\s+"
    rf"(?:marked\s+(?:as\s+)?)?deprecated"
    rf")\b",
    re.IGNORECASE,
)


def is_deprecation_message(msg: str) -> bool:
    return _DEPRECATION_RE.search(msg) is not None


def classify_message(msg: str) -> str:
    # Match deprecation phrasing (including adverbial, progressive/periphrastic,
    # and modal-future forms) so warnings mentioning keywords like 'guard' are
    # not misclassified into lifetime categories.
    if is_deprecation_message(msg):
        return "other"
    for cat, pat in _CATEGORY_PATTERNS:
        if pat.search(msg):
            return cat
    return "other"


def classify_fixture(path: pathlib.Path, suite: str) -> str:
    name = path.name.lower()
    if "exclusiv" in name:
        return "exclusivity"
    if "interior" in name:
        return "interior"
    if "accesses" in name:
        return "access-contract"
    if "linear" in name or "explicit_destroy" in name or "deinit" in name:
        return "linear"
    if "uninit" in name or "move" in name or "partial_move" in name or "init_fields" in name:
        return "init-deinit"
    if "match" in name or "enum" in name or "union" in name:
        return "match"
    if "origin" in name or "lifetime" in name or "reg_passable" in name:
        return "origin"
    if suite == "tier1_f15":
        return "origin"
    if suite == "tier1_f16":
        return "exclusivity"
    if suite == "tier1_f17":
        return "init-deinit"
    if suite == "tier1_f18":
        return "match"
    return "lifetime-other"


def message_tokens(msg: str) -> set[str]:
    return {
        tok
        for tok in _WORD_RE.findall(msg.lower())
        if len(tok) >= 4 and tok not in _STOPWORDS
    }


def semantic_match(oracle_msg: str, tool_msg: str, tool_code: str = "") -> bool:
    oc = classify_message(oracle_msg)
    tc = classify_message(f"{tool_code} {tool_msg}")
    if oc != "other" and tc == oc:
        return True
    # Treat linear/init-deinit overlap as semantically aligned when messages share intent.
    if {oc, tc} == {"linear", "init-deinit"}:
        return True
    ot = message_tokens(oracle_msg)
    tt = message_tokens(f"{tool_code.replace('_', ' ').replace('-', ' ')} {tool_msg}")
    if not ot or not tt:
        return False
    return len(ot & tt) >= 1


@dataclasses.dataclass(frozen=True)
class FixtureSpec:
    id: str
    suite: str
    path: pathlib.Path
    category: str
    is_fixture_copy: bool
    expected_from_lit: tuple[dict[str, Any], ...]


def parse_lit_expectations(path: pathlib.Path) -> tuple[dict[str, Any], ...]:
    out: list[dict[str, Any]] = []
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ()
    for idx, line in enumerate(lines, start=1):
        for m in _EXPECTED_DIAG_RE.finditer(line):
            off_raw = m.group("off")
            target_line = idx + int(off_raw) if off_raw is not None else idx
            out.append({
                "line": target_line,
                "severity": m.group("sev"),
                "message": m.group("msg"),
                "category": classify_message(m.group("msg")),
            })
    return tuple(out)


def discover_fixtures(
    repo_root: pathlib.Path,
    modular_dir: pathlib.Path,
    wanted_suites: set[str],
) -> list[FixtureSpec]:
    specs: list[FixtureSpec] = []
    tier1 = repo_root / "tests" / "v4" / "conformance" / "fixtures" / "lifetimes"

    def add_glob(suite: str, base_dir: pathlib.Path, pattern: str) -> None:
        if suite not in wanted_suites or not base_dir.is_dir():
            return
        for p in sorted(base_dir.glob(pattern)):
            if not p.is_file():
                continue
            rel_id = p.relative_to(repo_root).as_posix()
            specs.append(
                FixtureSpec(
                    id=rel_id,
                    suite=suite,
                    path=p,
                    category=classify_fixture(p, suite),
                    is_fixture_copy=p.name.endswith(".mojo.fixture"),
                    expected_from_lit=parse_lit_expectations(p),
                )
            )

    add_glob("tier1_f15", tier1, "t1_f15_*")
    add_glob("tier1_f16", tier1, "t1_f16_*")
    add_glob("tier1_f17", tier1, "t1_f17_*")
    if "tier1_f18" in wanted_suites:
        for fname in (
            "t1_f18_01_match_and_guard.mojo",
            "t1_f18_03_non_exhaustive_match_warn.mojo",
        ):
            p = tier1 / fname
            if p.is_file():
                specs.append(
                    FixtureSpec(
                        id=p.relative_to(repo_root).as_posix(),
                        suite="tier1_f18",
                        path=p,
                        category="match",
                        is_fixture_copy=False,
                        expected_from_lit=(),
                    )
                )

    parser_root = modular_dir / "Mojo" / "test" / "mojo-parser"
    if parser_root.is_dir():
        for p in sorted(parser_root.rglob("*.mojo")):
            if not p.is_file():
                continue
            rel = p.relative_to(parser_root).as_posix()
            if _CORE_PARSER_RE.search(rel):
                suite = "mojo_parser_core"
            elif _EXTENDED_PARSER_RE.search(rel):
                suite = "mojo_parser_extended"
            else:
                continue
            if suite not in wanted_suites:
                continue
            specs.append(
                FixtureSpec(
                    id=f"mojo-parser/{rel}",
                    suite=suite,
                    path=p,
                    category=classify_fixture(p, suite),
                    is_fixture_copy=False,
                    expected_from_lit=parse_lit_expectations(p),
                )
            )

    return specs


def resolve_mojo_env(repo_root: pathlib.Path) -> tuple[str, dict[str, str]]:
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
    raise RuntimeError("unable to locate mojo binary (expected .pixi/envs/default/bin/mojo or PATH)")


def get_mojo_version(mojo_bin: str, env: dict[str, str], repo_root: pathlib.Path) -> str:
    proc = subprocess.run(
        [mojo_bin, "--version"],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.stdout.strip() if proc.returncode == 0 else "unknown"


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def parse_mojo_diags(
    output: str,
    target_path: pathlib.Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Parse `mojo build` text diagnostics scoped to `target_path`."""
    resolved_target = os.path.realpath(target_path)
    target_name = target_path.name
    diags: list[dict[str, Any]] = []
    notes: list[dict[str, Any]] = []
    seen: set[tuple[int, int, str, str]] = set()
    for raw_line in output.splitlines():
        m = _MOJO_DIAG_RE.match(raw_line)
        if not m:
            continue
        dfile = m.group("file")
        if (
            os.path.realpath(dfile) != resolved_target
            and os.path.basename(dfile) != target_name
        ):
            continue
        line_no = int(m.group("line"))
        col_no = int(m.group("col"))
        sev = m.group("sev")
        msg = m.group("msg").strip()
        key = (line_no, col_no, sev, msg)
        if key in seen:
            continue
        seen.add(key)
        entry = {
            "line": line_no,
            "col": col_no,
            "severity": sev,
            "message": msg,
            "category": classify_message(msg),
        }
        if sev == "note":
            notes.append(entry)
        else:
            diags.append(entry)
    return diags, notes


def run_mojo_oracle_one(
    spec: FixtureSpec,
    mojo_bin: str,
    env: dict[str, str],
    extra_includes: list[str],
    timeout_s: float,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="mo_v4_life_oracle_") as td:
        td_path = pathlib.Path(td)
        if spec.is_fixture_copy:
            target = td_path / spec.path.name[: -len(".fixture")]
            shutil.copy2(spec.path, target)
        else:
            target = spec.path
        ll_out = td_path / "out.ll"
        cmd = [mojo_bin, "build", "--emit", "llvm"]
        for inc in extra_includes:
            cmd.extend(["-I", inc])
        cmd.extend([str(target), "-o", str(ll_out)])
        t0 = time.perf_counter_ns()
        timed_out = False
        try:
            proc = subprocess.run(
                cmd,
                cwd=REPO_ROOT,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
            rc = proc.returncode
            combined = f"{proc.stdout}\n{proc.stderr}"
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            rc = -1
            out_s = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            err_s = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            combined = f"{out_s}\n{err_s}"
        dt_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
        diags, notes = parse_mojo_diags(combined, target)
        return {
            "exit_code": rc,
            "timed_out": timed_out,
            "wall_ms": round(dt_ms, 2),
            "diagnostics": diags,
            "notes": notes,
        }


def load_cache(cache_path: pathlib.Path) -> dict[str, Any]:
    if not cache_path.is_file():
        return {"schema_version": 1, "entries": {}}
    try:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("entries"), dict):
            return data
    except (OSError, json.JSONDecodeError):
        pass
    return {"schema_version": 1, "entries": {}}


def save_cache(cache_path: pathlib.Path, data: dict[str, Any]) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp_path.replace(cache_path)


def oracle_cache_key(
    mojo_ver: str,
    file_sha: str,
    is_fixture_copy: bool,
    extra_includes: list[str],
) -> str:
    payload = json.dumps(
        {
            "mojo_ver": mojo_ver,
            "sha256": file_sha,
            "fixture_copy": is_fixture_copy,
            "includes": extra_includes,
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def run_tool_one(
    spec: FixtureSpec,
    bin_path: pathlib.Path,
    extra_includes: list[str],
    extra_args: list[str],
    timeout_s: float,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="mo_v4_life_tool_") as td:
        td_path = pathlib.Path(td)
        if spec.is_fixture_copy:
            target = td_path / spec.path.name[: -len(".fixture")]
            shutil.copy2(spec.path, target)
        else:
            target = spec.path
        cmd = [str(bin_path), "--output-format", "json"]
        for inc in extra_includes:
            cmd.extend(["-I", inc])
        cmd.extend(extra_args)
        cmd.append(str(target))
        t0 = time.perf_counter_ns()
        timed_out = False
        try:
            proc = subprocess.run(
                cmd,
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
            rc = proc.returncode
            stdout = proc.stdout
            stderr = proc.stderr
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            rc = -1
            stdout = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            stderr = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        dt_ms = (time.perf_counter_ns() - t0) / 1_000_000.0

        crashed = timed_out or rc not in (0, 1)
        parse_error = ""
        diags: list[dict[str, Any]] = []
        resolved_target = os.path.realpath(target)
        target_name = target.name
        try:
            payload = json.loads(stdout)
        except json.JSONDecodeError as exc:
            parse_error = f"invalid JSON stdout ({exc}); stderr={stderr[:300]!r}"
            crashed = True
            payload = None

        if isinstance(payload, dict):
            raw_diags = payload.get("diagnostics", [])
            if isinstance(raw_diags, list):
                for d in raw_diags:
                    if not isinstance(d, dict):
                        continue
                    sev = str(d.get("severity", "")).lower()
                    if sev not in ("error", "warning"):
                        continue
                    span = d.get("span") or {}
                    fpath = str(span.get("file", ""))
                    if (
                        fpath
                        and os.path.realpath(fpath) != resolved_target
                        and os.path.basename(fpath) != target_name
                    ):
                        continue
                    msg = str(d.get("message", "")).strip()
                    code = str(d.get("code", ""))
                    diags.append({
                        "line": int(span.get("line", 0)),
                        "col": int(span.get("col", 0)),
                        "severity": sev,
                        "code": code,
                        "message": msg,
                        "category": classify_message(f"{code} {msg}"),
                    })
        return {
            "exit_code": rc,
            "crashed": crashed,
            "timed_out": timed_out,
            "parse_error": parse_error,
            "stderr": stderr[:500] if stderr else "",
            "wall_ms": round(dt_ms, 2),
            "diagnostics": diags,
        }


def _new_counter() -> dict[str, int]:
    return {
        "total": 0,
        "exact_line_col_sev": 0,
        "line_sev": 0,
        "line_tol1_sev": 0,
        "msg_match": 0,
        "any_sev_line": 0,
    }


def _update_counter(counter: dict[str, int], match_info: dict[str, bool]) -> None:
    counter["total"] += 1
    for k in ("exact_line_col_sev", "line_sev", "line_tol1_sev", "msg_match", "any_sev_line"):
        if match_info[k]:
            counter[k] += 1


def _counter_rates(c: dict[str, int]) -> dict[str, Any]:
    total = c["total"]
    def pct(n: int) -> float:
        return round(n / total, 4) if total > 0 else 0.0
    return {
        **c,
        "exact_line_col_sev_recall": pct(c["exact_line_col_sev"]),
        "line_sev_recall": pct(c["line_sev"]),
        "line_tol1_sev_recall": pct(c["line_tol1_sev"]),
        "msg_match_recall": pct(c["msg_match"]),
        "any_sev_line_recall": pct(c["any_sev_line"]),
    }


def evaluate_fixture(
    spec: FixtureSpec,
    oracle: dict[str, Any],
    tool: dict[str, Any],
) -> dict[str, Any]:
    o_diags = oracle["diagnostics"]
    for od in o_diags:
        od["category"] = classify_message(od["message"])
    t_diags = tool["diagnostics"]
    o_errors = [d for d in o_diags if d["severity"] == "error"]
    t_errors = [d for d in t_diags if d["severity"] == "error"]
    is_negative = len(o_diags) > 0
    is_positive_fp = (not o_errors) and (len(t_errors) > 0)

    all_counts = _new_counter()
    life_counts = _new_counter()
    matched_records: list[dict[str, Any]] = []
    missed_records: list[dict[str, Any]] = []

    # One-to-one greedy matching on best score prevents one stray tool error from
    # inflating recall on files with many oracle diagnostics.
    used_exact: set[int] = set()
    used_line: set[int] = set()
    used_tol1: set[int] = set()
    used_msg: set[int] = set()
    used_any: set[int] = set()

    for od in o_diags:
        ol = od["line"]
        oc = od["col"]
        os_ = od["severity"]
        om = od["message"]
        ocat = od["category"]
        is_life = ocat in _LIFETIME_CAT_SET

        def pick_first(pred, used_set: set[int]) -> int | None:
            for idx, td in enumerate(t_diags):
                if idx not in used_set and pred(td):
                    used_set.add(idx)
                    return idx
            return None

        idx_exact = pick_first(
            lambda td: td["severity"] == os_ and td["line"] == ol and td["col"] == oc,
            used_exact,
        )
        idx_line = pick_first(
            lambda td: td["severity"] == os_ and td["line"] == ol,
            used_line,
        )
        idx_tol1 = pick_first(
            lambda td: td["severity"] == os_ and abs(td["line"] - ol) <= 1,
            used_tol1,
        )
        idx_msg = pick_first(
            lambda td: td["severity"] == os_
            and abs(td["line"] - ol) <= 1
            and semantic_match(om, td["message"], td.get("code", "")),
            used_msg,
        )
        idx_any = pick_first(
            lambda td: abs(td["line"] - ol) <= 1,
            used_any,
        )

        flags = {
            "exact_line_col_sev": idx_exact is not None,
            "line_sev": idx_line is not None,
            "line_tol1_sev": idx_tol1 is not None,
            "msg_match": idx_msg is not None,
            "any_sev_line": idx_any is not None,
        }
        _update_counter(all_counts, flags)
        if is_life:
            _update_counter(life_counts, flags)

        best_idx = (
            idx_exact if idx_exact is not None else
            idx_line if idx_line is not None else
            idx_msg if idx_msg is not None else
            idx_tol1 if idx_tol1 is not None else
            idx_any
        )
        rec = {
            "oracle": od,
            "is_lifetime_diag": is_life,
            "flags": flags,
            "matched_tool": t_diags[best_idx] if best_idx is not None else None,
        }
        if flags["line_sev"] or flags["msg_match"]:
            matched_records.append(rec)
        else:
            missed_records.append(rec)

    file_detected = is_negative and len(t_diags) > 0
    return {
        "id": spec.id,
        "suite": spec.suite,
        "category": spec.category,
        "path": str(spec.path),
        "is_negative": is_negative,
        "is_positive_fp": is_positive_fp,
        "file_detected": file_detected,
        "oracle_exit_code": oracle["exit_code"],
        "oracle_timed_out": oracle["timed_out"],
        "oracle_diag_count": len(o_diags),
        "oracle_error_count": len(o_errors),
        "oracle_warning_count": len(o_diags) - len(o_errors),
        "oracle_lifetime_diag_count": life_counts["total"],
        "lit_expected_count": len(spec.expected_from_lit),
        "tool_exit_code": tool["exit_code"],
        "tool_crashed": tool["crashed"],
        "tool_parse_error": tool["parse_error"],
        "tool_wall_ms": tool["wall_ms"],
        "tool_diag_count": len(t_diags),
        "tool_error_count": len(t_errors),
        "tool_warning_count": len(t_diags) - len(t_errors),
        "all_counts": all_counts,
        "lifetime_counts": life_counts,
        "matched": matched_records,
        "missed": missed_records,
        "extra_tool_diags": t_diags if not o_diags else [],
    }


def _fmt_pct(num: int, den: int) -> str:
    if den == 0:
        return "   n/a "
    return f"{(100.0 * num / den):6.1f}%"


def print_summary(
    fixture_results: list[dict[str, Any]],
    all_totals: dict[str, int],
    life_totals: dict[str, int],
    by_suite: dict[str, dict[str, dict[str, int]]],
    by_category: dict[str, dict[str, dict[str, int]]],
    cache_hits: int,
    cache_misses: int,
    verbose: bool,
) -> None:
    neg_files = [r for r in fixture_results if r["is_negative"]]
    pos_files = [r for r in fixture_results if r["oracle_error_count"] == 0]
    neg_detected = sum(1 for r in neg_files if r["file_detected"])
    pos_fps = sum(1 for r in pos_files if r["is_positive_fp"])
    crashes = sum(1 for r in fixture_results if r["tool_crashed"])

    print(
        f"Fixtures: {len(fixture_results)} total "
        f"({len(neg_files)} negative, {len(pos_files)} oracle-error-free) | "
        f"Oracle cache: {cache_hits} hits / {cache_misses} misses | "
        f"Crashes: {crashes}"
    )
    print(
        f"File-level negative detection: {neg_detected}/{len(neg_files)} "
        f"({_fmt_pct(neg_detected, len(neg_files)).strip()}) | "
        f"Positive false-positives: {pos_fps}/{len(pos_files)}"
    )
    print()
    hdr = (
        f"{'Metric':<24} {'Exact L:C:S':>14} {'Line+Sev':>14} "
        f"{'Line±1+Sev':>14} {'Msg+Line±1':>14} {'AnyLine±1':>14}"
    )
    print(hdr)
    print("-" * len(hdr))
    for label, c in (
        ("ALL oracle diags", all_totals),
        ("LIFETIME oracle diags", life_totals),
    ):
        den = c["total"]
        print(
            f"{label:<24} "
            f"{c['exact_line_col_sev']:>4}/{den:<3} {_fmt_pct(c['exact_line_col_sev'], den)}"
            f"{c['line_sev']:>4}/{den:<3} {_fmt_pct(c['line_sev'], den)}"
            f"{c['line_tol1_sev']:>4}/{den:<3} {_fmt_pct(c['line_tol1_sev'], den)}"
            f"{c['msg_match']:>4}/{den:<3} {_fmt_pct(c['msg_match'], den)}"
            f"{c['any_sev_line']:>4}/{den:<3} {_fmt_pct(c['any_sev_line'], den)}"
        )

    print("\nBy suite (LIFETIME oracle diags):")
    print(f"  {'Suite':<22} {'LifeDiags':>9} {'Exact L:C:S':>12} {'Line+Sev':>12} {'Msg+Line±1':>12}")
    for suite in sorted(by_suite):
        c = by_suite[suite]["lifetime"]
        den = c["total"]
        print(
            f"  {suite:<22} {den:>9} "
            f"{c['exact_line_col_sev']:>4}/{den:<4} "
            f"{c['line_sev']:>4}/{den:<4} "
            f"{c['msg_match']:>4}/{den:<4}"
        )

    print("\nBy category (LIFETIME oracle diags):")
    print(f"  {'Category':<22} {'LifeDiags':>9} {'Exact L:C:S':>12} {'Line+Sev':>12} {'Msg+Line±1':>12}")
    for cat in sorted(by_category):
        c = by_category[cat]["lifetime"]
        den = c["total"]
        if den == 0:
            continue
        print(
            f"  {cat:<22} {den:>9} "
            f"{c['exact_line_col_sev']:>4}/{den:<4} "
            f"{c['line_sev']:>4}/{den:<4} "
            f"{c['msg_match']:>4}/{den:<4}"
        )

    if verbose:
        print("\nPer-fixture misses (LIFETIME oracle diags):")
        for r in fixture_results:
            if r["tool_crashed"]:
                print(f"  [CRASH] {r['id']}: {r['tool_parse_error'] or r['tool_exit_code']}")
            for m in r["missed"]:
                if not m["is_lifetime_diag"]:
                    continue
                od = m["oracle"]
                print(
                    f"  [MISS] {r['id']}:{od['line']}:{od['col']} "
                    f"[{od['severity']}/{od['category']}] {od['message']}"
                )
            if r["is_positive_fp"]:
                for td in r["extra_tool_diags"][:3]:
                    print(
                        f"  [FP]   {r['id']}:{td['line']}:{td['col']} "
                        f"[{td['code']}] {td['message']}"
                    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run negative lifetime/exclusivity/origin/init-deinit/match fixtures against mojo 1.3.0 and mo-check"
    )
    parser.add_argument("--bin", type=pathlib.Path, default=DEFAULT_BIN, help="Path to mo-check binary")
    parser.add_argument(
        "--modular-dir",
        type=pathlib.Path,
        default=pathlib.Path(os.environ.get("MO_V4_MODULAR_DIR", str(DEFAULT_MODULAR_DIR))),
        help="Path to modular checkout containing Mojo/test/mojo-parser/",
    )
    parser.add_argument(
        "--suites",
        type=str,
        default=",".join(ALL_SUITES),
        help=f"Comma-separated suites (available: {','.join(ALL_SUITES)})",
    )
    parser.add_argument(
        "--cache-path",
        type=pathlib.Path,
        default=DEFAULT_CACHE_PATH,
        help="Path to cached mojo 1.3.0 oracle JSON file",
    )
    parser.add_argument("--refresh-cache", action="store_true", help="Re-run mojo 1.3.0 oracle and overwrite cache entries")
    parser.add_argument("--no-cache", action="store_true", help="Disable reading and writing the oracle cache")
    parser.add_argument("--strict-origins", action="store_true", help="Pass --strict-origins to mo-check")
    parser.add_argument(
        "--strict-generic-exclusivity",
        action="store_true",
        help="Pass --strict-generic-exclusivity to mo-check",
    )
    parser.add_argument("-I", "--extra-include", action="append", default=[], help="Extra -I include root (repeatable)")
    parser.add_argument("--extra-arg", action="append", default=[], help="Extra CLI flag for mo-check (repeatable)")
    parser.add_argument("--timeout", type=float, default=30.0, help="Per-file timeout in seconds")
    parser.add_argument("--oracle-jobs", type=int, default=4, help="Max concurrent mojo 1.3.0 oracle processes")
    parser.add_argument("--json-out", type=pathlib.Path, default=None, help="Write structured JSON report to path")
    parser.add_argument(
        "--min-recall",
        type=float,
        default=None,
        help="Exit 1 if lifetime_oracle line+sev recall is below this fraction [0.0, 1.0]",
    )
    parser.add_argument("--verbose", action="store_true", help="Print per-diagnostic misses and false positives")
    args = parser.parse_args()

    if not args.bin.is_file():
        print(f"error: binary not found: {args.bin}", file=sys.stderr)
        return 2

    wanted_suites = {s.strip() for s in args.suites.split(",") if s.strip()}
    unknown_suites = sorted(wanted_suites - set(ALL_SUITES))
    if unknown_suites:
        print(f"error: unknown suite(s): {', '.join(unknown_suites)}", file=sys.stderr)
        return 2

    parser_root = args.modular_dir / "Mojo" / "test" / "mojo-parser"
    external_suites = wanted_suites & {"mojo_parser_core", "mojo_parser_extended"}
    local_suites = wanted_suites - external_suites
    if external_suites and not parser_root.is_dir():
        print(
            f"[SKIP] external suite(s) {', '.join(sorted(external_suites))}: "
            f"modular parser dir not found: {parser_root}",
            flush=True,
        )

    specs = discover_fixtures(REPO_ROOT, args.modular_dir, wanted_suites)
    if not specs:
        if external_suites and not local_suites and not parser_root.is_dir():
            if args.json_out is not None:
                skipped_report = {
                    "bin": str(args.bin),
                    "modular_dir": str(args.modular_dir),
                    "suites": sorted(wanted_suites),
                    "skipped_suites": sorted(external_suites),
                    "summary": {
                        "total": 0,
                        "total_fixtures": 0,
                        "crashes": 0,
                        "positive_false_positives": 0,
                        "all_skipped": True,
                    },
                    "by_suite": {},
                    "by_category": {},
                    "fixtures": [],
                }
                args.json_out.parent.mkdir(parents=True, exist_ok=True)
                args.json_out.write_text(json.dumps(skipped_report, indent=2) + "\n", encoding="utf-8")
            return 0
        print("error: no matching fixtures discovered", file=sys.stderr)
        return 2

    mojo_bin, mojo_env = resolve_mojo_env(REPO_ROOT)
    mojo_ver = get_mojo_version(mojo_bin, mojo_env, REPO_ROOT)

    cache_data = {"schema_version": 1, "entries": {}} if args.no_cache else load_cache(args.cache_path)
    entries: dict[str, Any] = cache_data["entries"]

    oracle_results: dict[str, dict[str, Any]] = {}
    pending_specs: list[tuple[FixtureSpec, str]] = []
    cache_hits = 0
    cache_misses = 0

    for spec in specs:
        key = oracle_cache_key(mojo_ver, sha256_file(spec.path), spec.is_fixture_copy, args.extra_include)
        if not args.no_cache and not args.refresh_cache and key in entries:
            oracle_results[spec.id] = entries[key]
            cache_hits += 1
        else:
            pending_specs.append((spec, key))
            cache_misses += 1

    if pending_specs:
        workers = max(1, min(args.oracle_jobs, len(pending_specs)))
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            fut_map = {
                pool.submit(
                    run_mojo_oracle_one,
                    spec,
                    mojo_bin,
                    mojo_env,
                    args.extra_include,
                    args.timeout,
                ): (spec, key)
                for spec, key in pending_specs
            }
            for fut in concurrent.futures.as_completed(fut_map):
                spec, key = fut_map[fut]
                res = fut.result()
                oracle_results[spec.id] = res
                entries[key] = res
        if not args.no_cache:
            save_cache(args.cache_path, cache_data)

    tool_extra_args = list(args.extra_arg)
    if args.strict_origins:
        tool_extra_args.append("--strict-origins")
    if args.strict_generic_exclusivity:
        tool_extra_args.append("--strict-generic-exclusivity")

    all_totals = _new_counter()
    life_totals = _new_counter()
    by_suite: dict[str, dict[str, dict[str, int]]] = collections.defaultdict(
        lambda: {"all": _new_counter(), "lifetime": _new_counter()}
    )
    by_category: dict[str, dict[str, dict[str, int]]] = collections.defaultdict(
        lambda: {"all": _new_counter(), "lifetime": _new_counter()}
    )

    fixture_results: list[dict[str, Any]] = []
    for spec in specs:
        oracle_res = oracle_results[spec.id]
        tool_res = run_tool_one(
            spec,
            args.bin,
            args.extra_include,
            tool_extra_args,
            args.timeout,
        )
        ev = evaluate_fixture(spec, oracle_res, tool_res)
        fixture_results.append(ev)

        for k in all_totals:
            all_totals[k] += ev["all_counts"][k]
            life_totals[k] += ev["lifetime_counts"][k]
            by_suite[spec.suite]["all"][k] += ev["all_counts"][k]
            by_suite[spec.suite]["lifetime"][k] += ev["lifetime_counts"][k]
        for od in oracle_res["diagnostics"]:
            cat = od["category"]
            # Look up whether this diagnostic was matched in ev["matched"] or ev["missed"].
            rec = next((x for x in ev["matched"] if x["oracle"] is od), None)
            if rec is None:
                rec = next((x for x in ev["missed"] if x["oracle"] is od), None)
            if rec is not None:
                _update_counter(by_category[cat]["all"], rec["flags"])
                if rec["is_lifetime_diag"]:
                    _update_counter(by_category[cat]["lifetime"], rec["flags"])

    print_summary(
        fixture_results,
        all_totals,
        life_totals,
        by_suite,
        by_category,
        cache_hits,
        cache_misses,
        args.verbose,
    )

    neg_files = [r for r in fixture_results if r["is_negative"]]
    pos_files = [r for r in fixture_results if r["oracle_error_count"] == 0]
    neg_detected = sum(1 for r in neg_files if r["file_detected"])
    pos_fps = sum(1 for r in pos_files if r["is_positive_fp"])
    crashes = sum(1 for r in fixture_results if r["tool_crashed"])

    report = {
        "bin": str(args.bin),
        "modular_dir": str(args.modular_dir),
        "mojo_oracle_version": mojo_ver,
        "cache_path": None if args.no_cache else str(args.cache_path),
        "cache_hits": cache_hits,
        "cache_misses": cache_misses,
        "suites": sorted(wanted_suites),
        "tool_extra_args": tool_extra_args,
        "summary": {
            "total_fixtures": len(fixture_results),
            "negative_fixtures": len(neg_files),
            "oracle_error_free_fixtures": len(pos_files),
            "file_level_detected": neg_detected,
            "file_level_recall": round(neg_detected / len(neg_files), 4) if neg_files else 0.0,
            "positive_false_positives": pos_fps,
            "crashes": crashes,
            "all_oracle": _counter_rates(all_totals),
            "lifetime_oracle": _counter_rates(life_totals),
        },
        "by_suite": {
            s: {
                "all_oracle": _counter_rates(v["all"]),
                "lifetime_oracle": _counter_rates(v["lifetime"]),
            }
            for s, v in sorted(by_suite.items())
        },
        "by_category": {
            c: {
                "all_oracle": _counter_rates(v["all"]),
                "lifetime_oracle": _counter_rates(v["lifetime"]),
            }
            for c, v in sorted(by_category.items())
        },
        "fixtures": fixture_results,
    }

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if crashes > 0:
        return 1
    if args.min_recall is not None:
        actual = report["summary"]["lifetime_oracle"]["line_sev_recall"]
        if actual < args.min_recall:
            print(
                f"FAIL: lifetime_oracle line+sev recall {actual:.4f} < --min-recall {args.min_recall:.4f}",
                file=sys.stderr,
            )
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
