#!/usr/bin/env python3
"""Differential diagnostic runner comparing `mojo build` oracle vs `mo-check`.

Supports single files, directories, and named corpora (`stdlib`, `max`,
`kernels`, `mostra`, `motoml`, `mnist`). Caches oracle results in
`.cache/oracle_cache.json` keyed by `(mojo_version, sha256(file_bytes), extra_flags)`.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODULAR_DIR = os.environ.get("MO_V4_MODULAR_DIR", "/home/antigravity/deps/modular")
DEFAULT_DEPS_DIR = os.environ.get("MO_V4_DEPS_DIR", "/home/antigravity/deps")
DEFAULT_MOJO_BIN = os.environ.get(
    "MO_V4_MOJO_BIN",
    str(REPO_ROOT / ".pixi" / "envs" / "default" / "bin" / "mojo"),
)
DEFAULT_CHECKER_BIN = str(REPO_ROOT / "bin" / "mo-check")
DEFAULT_CACHE_PATH = str(REPO_ROOT / ".cache" / "oracle_cache.json")

ORACLE_WRAPPER_MESSAGE = "failed to parse the provided Mojo source module"
SKIP_DIR_NAMES = {".pixi", ".git", "build", "__pycache__", ".mojo_cache"}
VALID_SEVERITIES = {"error", "warning", "note", "remark"}


def corpus_registry(modular_dir: str, deps_dir: str) -> dict[str, dict[str, Any]]:
    """Return named corpus definitions parameterized by modular/deps roots."""
    mod = Path(modular_dir)
    deps = Path(deps_dir)
    return {
        "stdlib": {
            "root": mod / "Mojo" / "stdlib" / "std",
            "checker_includes": [],
            "oracle_includes": [],
        },
        "max": {
            "root": mod / "max" / "mojo" / "max",
            "checker_includes": [mod / "max" / "mojo"],
            "oracle_includes": [mod / "max" / "mojo"],
        },
        "kernels": {
            "root": mod / "max" / "kernels" / "src",
            "checker_includes": [mod / "max" / "kernels" / "src"],
            "oracle_includes": [mod / "max" / "kernels" / "src"],
        },
        "mostra": {
            "root": deps / "mostra" / "src",
            "checker_includes": [deps / "mostra" / "src"],
            "oracle_includes": [deps / "mostra" / "src"],
        },
        "motoml": {
            "root": deps / "motoml" / "src",
            "checker_includes": [deps / "motoml" / "src"],
            "oracle_includes": [deps / "motoml" / "src"],
        },
        "mnist": {
            "root": deps / "mnist_mojo" / "src",
            "checker_includes": [deps / "mnist_mojo" / "src"],
            "oracle_includes": [deps / "mnist_mojo" / "src"],
        },
    }


def build_mojo_env(mojo_bin: str) -> dict[str, str]:
    """Construct environment with CONDA_PREFIX and MODULAR_HOME for Mojo."""
    env = os.environ.copy()
    mojo_path = Path(mojo_bin)
    env_prefix = mojo_path.parent.parent
    conda_prefix = env.get("CONDA_PREFIX")
    if not conda_prefix or not Path(conda_prefix).is_dir():
        if env_prefix.is_dir():
            conda_prefix = str(env_prefix)
            env["CONDA_PREFIX"] = conda_prefix
    modular_home = env.get("MODULAR_HOME")
    if not modular_home or not Path(modular_home).is_dir():
        if conda_prefix:
            candidate = Path(conda_prefix) / "share" / "max"
            if candidate.is_dir():
                env["MODULAR_HOME"] = str(candidate)
    return env


def get_mojo_version(mojo_bin: str, env: dict[str, str]) -> str:
    """Query `mojo --version` string for cache keying."""
    try:
        proc = subprocess.run(
            [mojo_bin, "--version"],
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
        )
        text = (proc.stdout or proc.stderr).strip()
        first_line = text.splitlines()[0].strip() if text else "unknown"
        return first_line
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def peak_rss_mib() -> tuple[float, float]:
    """Return `(max_child_rss_mib, runner_self_rss_mib)`."""
    divisor = 1024.0 * 1024.0 if sys.platform == "darwin" else 1024.0
    child_rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / divisor
    self_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / divisor
    return (round(child_rss, 2), round(self_rss, 2))


def normalize_message(msg: str) -> str:
    """Collapse internal whitespace and trim surrounding whitespace."""
    return " ".join(msg.split())


def normalize_rel_path(diag_file: str, target_abs: str, base_dir: Path | None) -> str:
    """Normalize a diagnostic file path to a stable relative path."""
    if not diag_file or diag_file == "$SELF":
        target_path = Path(target_abs)
        if base_dir is not None:
            try:
                return target_path.resolve().relative_to(base_dir.resolve()).as_posix()
            except ValueError:
                pass
        return target_path.name
    if diag_file == "<unknown>":
        return "<unknown>"
    p = Path(diag_file)
    try:
        if p.resolve() == Path(target_abs).resolve():
            if base_dir is not None:
                try:
                    return p.resolve().relative_to(base_dir.resolve()).as_posix()
                except ValueError:
                    pass
            return p.name
    except OSError:
        pass
    if base_dir is not None and p.is_absolute():
        try:
            return p.resolve().relative_to(base_dir.resolve()).as_posix()
        except ValueError:
            pass
    return diag_file.replace("\\", "/")


def parse_oracle_output(
    stdout: str,
    stderr: str,
    target_abs: str,
) -> list[dict[str, Any]]:
    """Parse NDJSON diagnostics from `mojo build --diagnostic-format json`."""
    diags: list[dict[str, Any]] = []
    target_resolved = ""
    try:
        target_resolved = str(Path(target_abs).resolve())
    except OSError:
        target_resolved = target_abs

    # Primary diagnostics arrive on stderr; stdout may contain only the wrapper line.
    for stream in (stderr, stdout):
        for raw_line in stream.splitlines():
            line = raw_line.strip()
            if not line or not line.startswith("{"):
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(obj, dict):
                continue
            kind = str(obj.get("kind", "")).lower()
            message = str(obj.get("message", ""))
            diag_info = obj.get("diagnostic")
            # Skip wrapper line emitted on stdout when parsing fails.
            if diag_info is None and kind == "error" and message == ORACLE_WRAPPER_MESSAGE:
                continue
            if kind not in VALID_SEVERITIES:
                continue
            file_field = ""
            line_no = 0
            col_no = 0
            if isinstance(diag_info, dict):
                raw_file = str(diag_info.get("file", "") or "")
                if raw_file:
                    try:
                        if str(Path(raw_file).resolve()) == target_resolved:
                            file_field = "$SELF"
                        else:
                            file_field = raw_file
                    except OSError:
                        file_field = "$SELF" if raw_file == target_abs else raw_file
                loc = diag_info.get("location")
                if isinstance(loc, dict):
                    line_no = int(loc.get("line", 0) or 0)
                    col_no = int(loc.get("column", 0) or 0)
            else:
                file_field = "$SELF"
            diags.append(
                {
                    "file": file_field or "$SELF",
                    "line": line_no,
                    "col": col_no,
                    "severity": kind,
                    "message": message,
                }
            )
    return diags


def parse_checker_output(stdout: str, target_abs: str) -> tuple[bool, list[dict[str, Any]], str]:
    """Parse mo-check v1 JSON output, flattening nested notes into diagnostics."""
    text = stdout.strip()
    if not text:
        return (False, [], "empty stdout")
    payload: Any = None
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        # Fallback if any non-JSON preamble was printed before the JSON object.
        start = text.find("{")
        if start < 0:
            return (False, [], f"non-JSON stdout: {text[:200]}")
        try:
            payload = json.loads(text[start:])
        except json.JSONDecodeError as exc:
            return (False, [], f"invalid JSON stdout: {exc}")
    if not isinstance(payload, dict) or "diagnostics" not in payload:
        return (False, [], "JSON missing 'diagnostics' key")

    raw_diags = payload.get("diagnostics", [])
    if not isinstance(raw_diags, list):
        return (False, [], "JSON 'diagnostics' is not a list")

    diags: list[dict[str, Any]] = []
    for rec in raw_diags:
        if not isinstance(rec, dict):
            continue
        severity = str(rec.get("severity", "error")).lower()
        message = str(rec.get("message", ""))
        span = rec.get("span") if isinstance(rec.get("span"), dict) else {}
        diags.append(
            {
                "file": str(span.get("file", "") or target_abs),
                "line": int(span.get("line", 0) or 0),
                "col": int(span.get("col", 0) or 0),
                "severity": severity,
                "message": message,
                "code": str(rec.get("code", "") or ""),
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
                        "file": str(nspan.get("file", "") or target_abs),
                        "line": int(nspan.get("line", 0) or 0),
                        "col": int(nspan.get("col", 0) or 0),
                        "severity": "note",
                        "message": str(note.get("message", "")),
                        "code": "",
                    }
                )
    return (True, diags, "")


class OracleCache:
    """Thread-safe persistent JSON cache for oracle results."""

    def __init__(self, path: Path | None, enabled: bool) -> None:
        self.path = path
        self.enabled = enabled and path is not None
        self._lock = threading.Lock()
        self._entries: dict[str, dict[str, Any]] = {}
        self._dirty = False
        if self.enabled and self.path is not None and self.path.is_file():
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                if (
                    isinstance(data, dict)
                    and data.get("schema_version") == 1
                    and isinstance(data.get("entries"), dict)
                ):
                    self._entries = data["entries"]
            except (OSError, json.JSONDecodeError):
                self._entries = {}

    @staticmethod
    def make_key(mojo_version: str, sha256_hex: str, extra_flags: list[str]) -> str:
        return json.dumps([mojo_version, sha256_hex, extra_flags], separators=(",", ":"))

    def get(self, key: str) -> dict[str, Any] | None:
        if not self.enabled:
            return None
        with self._lock:
            val = self._entries.get(key)
            return dict(val) if val is not None else None

    def put(self, key: str, value: dict[str, Any]) -> None:
        if not self.enabled:
            return
        with self._lock:
            self._entries[key] = value
            self._dirty = True

    def save(self) -> None:
        if not self.enabled or not self._dirty or self.path is None:
            return
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = self.path.with_suffix(self.path.suffix + f".tmp.{os.getpid()}")
            payload = {"schema_version": 1, "entries": self._entries}
            tmp_path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
            os.replace(tmp_path, self.path)
            self._dirty = False


def collect_mojo_files(path: Path) -> list[Path]:
    """Collect `.mojo`/`.🔥` files from a file or directory deterministically."""
    if path.is_file():
        return [path]
    if not path.is_dir():
        return []
    out: list[Path] = []
    for root, dirs, files in os.walk(path):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIR_NAMES)
        for fn in sorted(files):
            if fn.endswith(".mojo") or fn.endswith(".🔥"):
                out.append(Path(root) / fn)
    return out


def resolve_targets(
    args: argparse.Namespace,
    registry: dict[str, dict[str, Any]],
) -> tuple[list[tuple[Path, Path, list[str], list[str]]], list[str]]:
    """Return `(targets, warnings)` where each target is `(file_path, base_dir, checker_inc, oracle_inc)`."""
    targets: list[tuple[Path, Path, list[str], list[str]]] = []
    warnings: list[str] = []
    seen: set[Path] = set()

    extra_includes = [str(Path(p)) for p in args.include_dir]

    selected_corpora: list[str] = []
    for entry in args.corpus:
        for name in entry.split(","):
            name = name.strip()
            if name:
                selected_corpora.append(name)

    for name in selected_corpora:
        if name not in registry:
            raise SystemExit(
                f"Unknown corpus '{name}'. Valid corpora: {', '.join(sorted(registry))}"
            )
        spec = registry[name]
        root: Path = spec["root"]
        if not root.exists():
            warnings.append(f"Corpus '{name}' root missing: {root}")
            continue
        c_inc = [str(p) for p in spec["checker_includes"] if p.exists()] + extra_includes
        o_inc = [str(p) for p in spec["oracle_includes"] if p.exists()] + extra_includes
        for fpath in collect_mojo_files(root):
            resolved = fpath.resolve()
            if resolved not in seen:
                seen.add(resolved)
                targets.append((fpath, root, c_inc, o_inc))

    explicit_paths = list(args.paths or []) + list(args.positional_paths or [])
    for raw in explicit_paths:
        p = Path(raw)
        if not p.exists():
            warnings.append(f"Path missing: {p}")
            continue
        base = p if p.is_dir() else p.parent
        for fpath in collect_mojo_files(p):
            resolved = fpath.resolve()
            if resolved not in seen:
                seen.add(resolved)
                targets.append((fpath, base, extra_includes, extra_includes))

    if not targets and not warnings:
        raise SystemExit("No input files specified. Pass --corpus, --paths, or file arguments.")
    return (targets, warnings)


def run_oracle_one(
    file_path: Path,
    mojo_bin: str,
    mojo_env: dict[str, str],
    mojo_version: str,
    include_dirs: list[str],
    defines: list[str],
    oracle_flags: list[str],
    cache: OracleCache,
    timeout_s: float,
) -> dict[str, Any]:
    """Run or fetch cached `mojo build --diagnostic-format json --emit llvm` result."""
    try:
        file_bytes = file_path.read_bytes()
    except OSError as exc:
        return {
            "cached": False,
            "ok": False,
            "exit_code": -1,
            "timeout": False,
            "crash": True,
            "error": str(exc),
            "diagnostics": [],
        }

    sha = hashlib.sha256(file_bytes).hexdigest()
    extra_flags: list[str] = []
    for inc in include_dirs:
        extra_flags.extend(["-I", inc])
    for d in defines:
        extra_flags.extend(["-D", d])
    extra_flags.extend(oracle_flags)

    key = OracleCache.make_key(mojo_version, sha, extra_flags)
    cached = cache.get(key)
    if cached is not None:
        cached["cached"] = True
        return cached

    with tempfile.TemporaryDirectory(prefix="mo_oracle_") as td:
        out_ll = os.path.join(td, "out.ll")
        cmd = [
            mojo_bin,
            "build",
            "--diagnostic-format",
            "json",
            "--emit",
            "llvm",
            *extra_flags,
            str(file_path),
            "-o",
            out_ll,
        ]
        try:
            proc = subprocess.run(
                cmd,
                env=mojo_env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
        except subprocess.TimeoutExpired:
            return {
                "cached": False,
                "ok": False,
                "exit_code": -1,
                "timeout": True,
                "crash": False,
                "error": f"oracle timeout after {timeout_s}s",
                "diagnostics": [],
            }
        except OSError as exc:
            return {
                "cached": False,
                "ok": False,
                "exit_code": -1,
                "timeout": False,
                "crash": True,
                "error": str(exc),
                "diagnostics": [],
            }

    diags = parse_oracle_output(proc.stdout, proc.stderr, str(file_path))
    has_error = any(d["severity"] == "error" for d in diags)
    crash = proc.returncode < 0
    result = {
        "cached": False,
        "ok": proc.returncode == 0 and not has_error,
        "exit_code": proc.returncode,
        "timeout": False,
        "crash": crash,
        "error": "" if not crash else f"signal {-proc.returncode}",
        "diagnostics": diags,
    }
    if not crash:
        cache.put(key, {k: v for k, v in result.items() if k != "cached"})
    return result


def run_checker_one(
    file_path: Path,
    checker_bin: str,
    include_dirs: list[str],
    defines: list[str],
    checker_flags: list[str],
    timeout_s: float,
) -> dict[str, Any]:
    """Run checker binary with `--output-format json` on one file."""
    cmd = [checker_bin, "--output-format", "json"]
    for inc in include_dirs:
        cmd.extend(["-I", inc])
    for d in defines:
        cmd.extend(["-D", d])
    cmd.extend(checker_flags)
    cmd.append(str(file_path))

    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        return {
            "ok": False,
            "exit_code": -1,
            "timeout": True,
            "crash": False,
            "error": f"checker timeout after {timeout_s}s",
            "diagnostics": [],
        }
    except OSError as exc:
        return {
            "ok": False,
            "exit_code": -1,
            "timeout": False,
            "crash": True,
            "error": str(exc),
            "diagnostics": [],
        }

    if proc.returncode < 0:
        return {
            "ok": False,
            "exit_code": proc.returncode,
            "timeout": False,
            "crash": True,
            "error": f"signal {-proc.returncode}: {(proc.stderr or '')[:200]}",
            "diagnostics": [],
        }

    parsed_ok, diags, err = parse_checker_output(proc.stdout, str(file_path))
    if not parsed_ok:
        return {
            "ok": False,
            "exit_code": proc.returncode,
            "timeout": False,
            "crash": True,
            "error": f"{err} | stderr: {(proc.stderr or '')[:200]}",
            "diagnostics": [],
        }

    has_error = any(d["severity"] == "error" for d in diags)
    return {
        "ok": proc.returncode == 0 and not has_error,
        "exit_code": proc.returncode,
        "timeout": False,
        "crash": False,
        "error": "",
        "diagnostics": diags,
    }


def multiset_match_counts(
    oracle_items: list[tuple[Any, ...]],
    checker_items: list[tuple[Any, ...]],
) -> tuple[int, int, int]:
    """Return `(true_positives, false_positives, false_negatives)` over multisets."""
    from collections import Counter

    oc = Counter(oracle_items)
    cc = Counter(checker_items)
    tp = sum(min(oc[k], cc[k]) for k in oc)
    fp = sum(cc.values()) - tp
    fn = sum(oc.values()) - tp
    return (tp, fp, fn)


def safe_ratio(num: int, den: int) -> float:
    return 1.0 if den == 0 else round(num / den, 6)


def filter_severities(diags: list[dict[str, Any]], include_notes: bool) -> list[dict[str, Any]]:
    if include_notes:
        return diags
    return [d for d in diags if d["severity"] != "note"]


def to_exact_tuples(
    diags: list[dict[str, Any]],
    target_abs: str,
    base_dir: Path,
) -> list[tuple[str, int, int, str, str]]:
    out = []
    for d in diags:
        rel = normalize_rel_path(d.get("file", ""), target_abs, base_dir)
        out.append(
            (
                rel,
                int(d.get("line", 0)),
                int(d.get("col", 0)),
                str(d.get("severity", "")),
                normalize_message(str(d.get("message", ""))),
            )
        )
    return out


def to_loc_tuples(
    diags: list[dict[str, Any]],
    target_abs: str,
    base_dir: Path,
) -> list[tuple[str, int, int, str]]:
    out = []
    for d in diags:
        rel = normalize_rel_path(d.get("file", ""), target_abs, base_dir)
        out.append((rel, int(d.get("line", 0)), int(d.get("col", 0)), str(d.get("severity", ""))))
    return out


def to_line_tuples(
    diags: list[dict[str, Any]],
    target_abs: str,
    base_dir: Path,
) -> list[tuple[str, int, str]]:
    out = []
    for d in diags:
        rel = normalize_rel_path(d.get("file", ""), target_abs, base_dir)
        out.append((rel, int(d.get("line", 0)), str(d.get("severity", ""))))
    return out


def process_one(
    target: tuple[Path, Path, list[str], list[str]],
    args: argparse.Namespace,
    mojo_env: dict[str, str],
    mojo_version: str,
    cache: OracleCache,
) -> dict[str, Any]:
    file_path, base_dir, checker_inc, oracle_inc = target
    rel_path = normalize_rel_path(str(file_path), str(file_path), base_dir)

    checker_res = run_checker_one(
        file_path,
        args.bin,
        checker_inc,
        args.define,
        args.checker_flag,
        args.checker_timeout,
    )
    c_err = sum(1 for d in checker_res["diagnostics"] if d["severity"] == "error")
    c_warn = sum(1 for d in checker_res["diagnostics"] if d["severity"] == "warning")
    c_note = sum(1 for d in checker_res["diagnostics"] if d["severity"] == "note")

    rec: dict[str, Any] = {
        "file": rel_path,
        "abs_path": str(file_path),
        "checker_ok": checker_res["ok"],
        "checker_exit_code": checker_res["exit_code"],
        "checker_timeout": checker_res["timeout"],
        "checker_crash": checker_res["crash"],
        "checker_error": checker_res["error"],
        "checker_counts": {"errors": c_err, "warnings": c_warn, "notes": c_note},
    }

    if args.skip_oracle:
        return rec

    oracle_res = run_oracle_one(
        file_path,
        args.mojo,
        mojo_env,
        mojo_version,
        oracle_inc,
        args.define,
        args.oracle_flag,
        cache,
        args.oracle_timeout,
    )
    o_err = sum(1 for d in oracle_res["diagnostics"] if d["severity"] == "error")
    o_warn = sum(1 for d in oracle_res["diagnostics"] if d["severity"] == "warning")
    o_note = sum(1 for d in oracle_res["diagnostics"] if d["severity"] == "note")

    include_notes = not args.exclude_notes
    o_cmp = filter_severities(oracle_res["diagnostics"], include_notes)
    c_cmp = filter_severities(checker_res["diagnostics"], include_notes)

    o_exact = to_exact_tuples(o_cmp, str(file_path), base_dir)
    c_exact = to_exact_tuples(c_cmp, str(file_path), base_dir)
    tp_exact, fp_exact, fn_exact = multiset_match_counts(o_exact, c_exact)

    tp_loc, _, _ = multiset_match_counts(
        to_loc_tuples(o_cmp, str(file_path), base_dir),
        to_loc_tuples(c_cmp, str(file_path), base_dir),
    )
    tp_line, _, _ = multiset_match_counts(
        to_line_tuples(o_cmp, str(file_path), base_dir),
        to_line_tuples(c_cmp, str(file_path), base_dir),
    )

    o_ew = filter_severities(oracle_res["diagnostics"], False)
    c_ew = filter_severities(checker_res["diagnostics"], False)
    tp_ew, fp_ew, fn_ew = multiset_match_counts(
        to_exact_tuples(o_ew, str(file_path), base_dir),
        to_exact_tuples(c_ew, str(file_path), base_dir),
    )

    file_fp = bool(oracle_res["ok"] and not checker_res["ok"])
    file_fn = bool(not oracle_res["ok"] and checker_res["ok"])

    rec.update(
        {
            "oracle_ok": oracle_res["ok"],
            "oracle_exit_code": oracle_res["exit_code"],
            "oracle_timeout": oracle_res["timeout"],
            "oracle_crash": oracle_res["crash"],
            "oracle_error": oracle_res["error"],
            "oracle_cached": oracle_res.get("cached", False),
            "oracle_counts": {"errors": o_err, "warnings": o_warn, "notes": o_note},
            "file_fp": file_fp,
            "file_fn": file_fn,
            "exact_tp": tp_exact,
            "exact_fp": fp_exact,
            "exact_fn": fn_exact,
            "loc_tp": tp_loc,
            "line_tp": tp_line,
            "ew_tp": tp_ew,
            "ew_fp": fp_ew,
            "ew_fn": fn_ew,
            "has_diff": file_fp or file_fn or fp_exact > 0 or fn_exact > 0,
            "oracle_diagnostics": oracle_res["diagnostics"] if (file_fp or file_fn or fp_exact or fn_exact) else [],
            "checker_diagnostics": checker_res["diagnostics"] if (file_fp or file_fn or fp_exact or fn_exact) else [],
        }
    )
    return rec


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Differential diagnostic runner: mojo oracle vs mo-check JSON."
    )
    parser.add_argument("--bin", default=DEFAULT_CHECKER_BIN, help="Path to checker binary")
    parser.add_argument("--mojo", default=DEFAULT_MOJO_BIN, help="Path to mojo oracle binary")
    parser.add_argument(
        "--modular-dir",
        default=DEFAULT_MODULAR_DIR,
        help="Modular repo root (env MO_V4_MODULAR_DIR)",
    )
    parser.add_argument(
        "--deps-dir",
        default=DEFAULT_DEPS_DIR,
        help="Deps root containing mostra/motoml/mnist_mojo (env MO_V4_DEPS_DIR)",
    )
    parser.add_argument(
        "--corpus",
        action="append",
        default=[],
        help="Named corpus (stdlib, max, kernels, mostra, motoml, mnist); repeatable or comma-separated",
    )
    parser.add_argument("--paths", nargs="+", default=[], help="Explicit file or directory paths")
    parser.add_argument("positional_paths", nargs="*", help="Additional file or directory paths")
    parser.add_argument("-I", dest="include_dir", action="append", default=[], help="Include search dir")
    parser.add_argument("-D", dest="define", action="append", default=[], help="Comptime define")
    parser.add_argument("--checker-flag", action="append", default=[], help="Extra flag for checker")
    parser.add_argument("--oracle-flag", action="append", default=[], help="Extra flag for mojo oracle")
    parser.add_argument("--skip-oracle", action="store_true", help="Run checker only")
    parser.add_argument("--exclude-notes", action="store_true", help="Exclude notes from primary diag diff")
    parser.add_argument("--cache", default=DEFAULT_CACHE_PATH, help="Oracle cache JSON path")
    parser.add_argument("--no-cache", action="store_true", help="Disable oracle cache")
    parser.add_argument("--json-out", default="", help="Write JSON report to path")
    parser.add_argument("--max-diff-files", type=int, default=200, help="Max diff entries kept in JSON")
    parser.add_argument("--limit", type=int, default=0, help="Limit number of files processed (0 = all)")
    parser.add_argument(
        "-j",
        "--jobs",
        type=int,
        default=min(8, os.cpu_count() or 1),
        help="Parallel worker threads",
    )
    parser.add_argument("--oracle-timeout", type=float, default=60.0, help="Oracle timeout (seconds)")
    parser.add_argument("--checker-timeout", type=float, default=30.0, help="Checker timeout (seconds)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not Path(args.bin).is_file():
        print(f"error: checker binary not found: {args.bin}", file=sys.stderr)
        return 2
    if not args.skip_oracle and not Path(args.mojo).is_file():
        print(f"error: mojo oracle binary not found: {args.mojo}", file=sys.stderr)
        return 2

    registry = corpus_registry(args.modular_dir, args.deps_dir)
    targets, warnings = resolve_targets(args, registry)
    for w in warnings:
        print(f"warning: {w}", file=sys.stderr)
    if args.limit > 0:
        targets = targets[: args.limit]

    mojo_env = build_mojo_env(args.mojo)
    mojo_version = "skipped" if args.skip_oracle else get_mojo_version(args.mojo, mojo_env)
    cache_path = None if args.no_cache else Path(args.cache)
    cache = OracleCache(cache_path, enabled=(not args.skip_oracle and not args.no_cache))

    t0 = time.monotonic()
    results: list[dict[str, Any]] = []
    jobs = max(1, args.jobs)
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futs = [pool.submit(process_one, tgt, args, mojo_env, mojo_version, cache) for tgt in targets]
        for fut in as_completed(futs):
            results.append(fut.result())
    results.sort(key=lambda r: r["file"])
    wall_time_s = round(time.monotonic() - t0, 3)
    cache.save()

    child_rss_mib, runner_rss_mib = peak_rss_mib()

    n_files = len(results)
    checker_ok = sum(1 for r in results if r["checker_ok"])
    checker_err = n_files - checker_ok
    checker_timeouts = sum(1 for r in results if r["checker_timeout"])
    checker_crashes = sum(1 for r in results if r["checker_crash"])
    total_c_errors = sum(r["checker_counts"]["errors"] for r in results)
    total_c_warnings = sum(r["checker_counts"]["warnings"] for r in results)
    total_c_notes = sum(r["checker_counts"]["notes"] for r in results)

    summary: dict[str, Any] = {
        "schema_version": 1,
        "mode": "skip_oracle" if args.skip_oracle else "differential",
        "mojo_version": mojo_version,
        "checker_bin": args.bin,
        "files": n_files,
        "checker_ok": checker_ok,
        "checker_err": checker_err,
        "checker_timeouts": checker_timeouts,
        "checker_crashes": checker_crashes,
        "checker_total_errors": total_c_errors,
        "checker_total_warnings": total_c_warnings,
        "checker_total_notes": total_c_notes,
        "wall_time_s": wall_time_s,
        "peak_rss_mib": child_rss_mib,
        "runner_rss_mib": runner_rss_mib,
    }

    diff_entries: list[dict[str, Any]] = []
    if not args.skip_oracle:
        oracle_ok = sum(1 for r in results if r["oracle_ok"])
        oracle_err = n_files - oracle_ok
        oracle_cached = sum(1 for r in results if r.get("oracle_cached"))
        oracle_timeouts = sum(1 for r in results if r["oracle_timeout"])
        oracle_crashes = sum(1 for r in results if r["oracle_crash"])
        total_o_errors = sum(r["oracle_counts"]["errors"] for r in results)
        total_o_warnings = sum(r["oracle_counts"]["warnings"] for r in results)
        total_o_notes = sum(r["oracle_counts"]["notes"] for r in results)

        file_fp = sum(1 for r in results if r["file_fp"])
        file_fn = sum(1 for r in results if r["file_fn"])
        file_tp = sum(1 for r in results if (not r["oracle_ok"] and not r["checker_ok"]))

        exact_tp = sum(r["exact_tp"] for r in results)
        exact_fp = sum(r["exact_fp"] for r in results)
        exact_fn = sum(r["exact_fn"] for r in results)
        loc_tp = sum(r["loc_tp"] for r in results)
        line_tp = sum(r["line_tp"] for r in results)
        ew_tp = sum(r["ew_tp"] for r in results)
        ew_fp = sum(r["ew_fp"] for r in results)
        ew_fn = sum(r["ew_fn"] for r in results)

        precision = safe_ratio(exact_tp, exact_tp + exact_fp)
        recall = safe_ratio(exact_tp, exact_tp + exact_fn)
        file_precision = safe_ratio(file_tp, file_tp + file_fp)
        file_recall = safe_ratio(file_tp, file_tp + file_fn)
        ew_precision = safe_ratio(ew_tp, ew_tp + ew_fp)
        ew_recall = safe_ratio(ew_tp, ew_tp + ew_fn)

        summary.update(
            {
                "oracle_ok": oracle_ok,
                "oracle_err": oracle_err,
                "oracle_cached": oracle_cached,
                "oracle_timeouts": oracle_timeouts,
                "oracle_crashes": oracle_crashes,
                "oracle_total_errors": total_o_errors,
                "oracle_total_warnings": total_o_warnings,
                "oracle_total_notes": total_o_notes,
                "file_false_positives": file_fp,
                "file_false_negatives": file_fn,
                "false_positives": exact_fp,
                "false_negatives": exact_fn,
                "diag_false_positives": exact_fp,
                "diag_false_negatives": exact_fn,
                "exact_loc_msg_matches": exact_tp,
                "loc_severity_matches": loc_tp,
                "line_severity_matches": line_tp,
                "precision": precision,
                "recall": recall,
                "file_precision": file_precision,
                "file_recall": file_recall,
                "errors_warnings_only": {
                    "exact_loc_msg_matches": ew_tp,
                    "false_positives": ew_fp,
                    "false_negatives": ew_fn,
                    "precision": ew_precision,
                    "recall": ew_recall,
                },
                "include_notes": not args.exclude_notes,
            }
        )
        diff_entries = [r for r in results if r.get("has_diff")]
        if args.max_diff_files > 0:
            diff_entries = diff_entries[: args.max_diff_files]

    if args.skip_oracle:
        print(
            f"files={n_files} checker_ok={checker_ok} checker_err={checker_err} "
            f"errors={total_c_errors} warnings={total_c_warnings} notes={total_c_notes} "
            f"crashes={checker_crashes} timeouts={checker_timeouts} "
            f"wall={wall_time_s}s peak_rss={child_rss_mib}MiB"
        )
    else:
        print(
            f"files={n_files} oracle_ok={summary['oracle_ok']} oracle_err={summary['oracle_err']} "
            f"(cached={summary['oracle_cached']}) checker_ok={checker_ok} checker_err={checker_err}\n"
            f"file_fp={summary['file_false_positives']} file_fn={summary['file_false_negatives']} "
            f"diag_fp={summary['false_positives']} diag_fn={summary['false_negatives']} "
            f"exact_loc_msg_matches={summary['exact_loc_msg_matches']} "
            f"loc_matches={summary['loc_severity_matches']} line_matches={summary['line_severity_matches']}\n"
            f"precision={summary['precision']:.4f} recall={summary['recall']:.4f} "
            f"file_precision={summary['file_precision']:.4f} file_recall={summary['file_recall']:.4f} "
            f"ew_precision={summary['errors_warnings_only']['precision']:.4f} "
            f"ew_recall={summary['errors_warnings_only']['recall']:.4f}\n"
            f"wall={wall_time_s}s peak_rss={child_rss_mib}MiB"
        )

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "summary": summary,
            "warnings": warnings,
            "diffs": diff_entries if not args.skip_oracle else [],
            "results": [
                {k: v for k, v in r.items() if k not in ("oracle_diagnostics", "checker_diagnostics")}
                for r in results
            ],
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
