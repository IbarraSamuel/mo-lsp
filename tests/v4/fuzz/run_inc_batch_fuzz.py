#!/usr/bin/env python3
"""Incremental-vs-batch equivalence fuzzer for `mo-lsp-v4` and `mo-check-v4`.

Replays:
1. Real git commit histories (`.mojo` files with >=2 commits) from `mo-lsp`
   (`src/mo_check/`, `src/mo_v4/`) and `/home/antigravity/deps/modular`
   (when history has >1 commit on `.mojo` files).
2. Deterministic seeded multi-edit sequences on real `.mojo` files from
   `Mojo/stdlib` and `src/mo_v4/`.

After every `didOpen` and `didChange`, drains `textDocument/publishDiagnostics`
via a synchronous FIFO barrier and asserts exact normalized equivalence
`(line, col, severity, message)` against a fresh batch
`bin/mo-check-v4 --output-format json` run on the exact resulting file text.
On any mismatch, also checks `incremental_lsp` vs a fresh `didOpen` LSP session
to classify `[INCREMENTAL_STATE_DRIFT]` vs `[LSP_VS_BATCH_DIFF]`.
Also runs `python3 tools/v4_test.py --filter test_query_db` to verify
`query_db` `debug_reverify` mode unless `--skip-unit` is passed.
"""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import difflib
import json
import os
import pathlib
import random
import select
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, field
from typing import Any


REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
MODULAR_DIR = pathlib.Path(os.environ.get("MO_V4_MODULAR_DIR", "/home/antigravity/deps/modular"))


# ---------------------------------------------------------------------------
# UTF-16 & LSP Incremental Diff Helpers
# ---------------------------------------------------------------------------


def utf16_len(text: str) -> int:
    return len(text.encode("utf-16-le")) // 2


def split_lines_keepends(text: str) -> list[str]:
    """Split on LF / CRLF / CR while keeping exact line terminators."""
    lines: list[str] = []
    i = 0
    n = len(text)
    start = 0
    while i < n:
        ch = text[i]
        if ch == "\n":
            lines.append(text[start : i + 1])
            i += 1
            start = i
        elif ch == "\r":
            if i + 1 < n and text[i + 1] == "\n":
                lines.append(text[start : i + 2])
                i += 2
            else:
                lines.append(text[start : i + 1])
                i += 1
            start = i
        else:
            i += 1
    if start < n:
        lines.append(text[start:])
    return lines


def line_col_utf16_end(lines: list[str]) -> tuple[int, int]:
    """Return LSP (line, utf16_char) position at the very end of `lines`."""
    if not lines:
        return (0, 0)
    last = lines[-1]
    if last.endswith("\r\n") or last.endswith("\n") or last.endswith("\r"):
        return (len(lines), 0)
    return (len(lines) - 1, utf16_len(last))


def pos_at_line_start(lines: list[str], line_idx: int) -> tuple[int, int]:
    if line_idx <= 0:
        return (0, 0)
    if line_idx >= len(lines):
        return line_col_utf16_end(lines)
    return (line_idx, 0)


def pos_to_char_offset(text: str, line: int, utf16_char: int) -> int:
    lines = split_lines_keepends(text)
    if line < 0:
        return 0
    if line >= len(lines):
        return len(text)
    base = sum(len(ln) for ln in lines[:line])
    cur = lines[line]
    # Clamp strictly before line ending if utf16_char stays on this line.
    units = 0
    for idx, ch in enumerate(cur):
        if units >= utf16_char:
            return base + idx
        units += utf16_len(ch)
    return base + len(cur)


def apply_lsp_edits(text: str, edits: list[dict[str, Any]]) -> str:
    cur = text
    for edit in edits:
        rng = edit.get("range")
        if rng is None:
            cur = edit["text"]
            continue
        start_off = pos_to_char_offset(cur, rng["start"]["line"], rng["start"]["character"])
        end_off = pos_to_char_offset(cur, rng["end"]["line"], rng["end"]["character"])
        if end_off < start_off:
            end_off = start_off
        cur = cur[:start_off] + edit["text"] + cur[end_off:]
    return cur


def compute_lsp_edits(old_text: str, new_text: str) -> list[dict[str, Any]]:
    """Compute minimal reverse-ordered LSP incremental edits old_text -> new_text."""
    if old_text == new_text:
        return []
    old_lines = split_lines_keepends(old_text)
    new_lines = split_lines_keepends(new_text)
    sm = difflib.SequenceMatcher(None, old_lines, new_lines, autojunk=False)
    opcodes = [op for op in sm.get_opcodes() if op[0] != "equal"]
    edits: list[dict[str, Any]] = []
    # Apply from bottom to top so earlier line indices never shift.
    for _tag, i1, i2, j1, j2 in reversed(opcodes):
        s_line, s_char = pos_at_line_start(old_lines, i1)
        e_line, e_char = pos_at_line_start(old_lines, i2)
        rep = "".join(new_lines[j1:j2])
        edits.append(
            {
                "range": {
                    "start": {"line": s_line, "character": s_char},
                    "end": {"line": e_line, "character": e_char},
                },
                "text": rep,
            }
        )
    # Sanity invariant: applying our generated LSP edits must reproduce new_text verbatim.
    rebuilt = apply_lsp_edits(old_text, edits)
    if rebuilt != new_text:
        return [{"text": new_text}]
    return edits


# ---------------------------------------------------------------------------
# Diagnostics Normalization
# ---------------------------------------------------------------------------

NormDiag = tuple[int, int, str, str]  # (1-based line, 1-based col, severity, message)


def normalize_lsp_diags(diags: list[dict[str, Any]]) -> list[NormDiag]:
    out: list[NormDiag] = []
    sev_map = {1: "error", 2: "warning", 3: "note", 4: "note"}
    for d in diags:
        sev = sev_map.get(int(d.get("severity", 1)), "note")
        if sev == "note":
            continue
        start = d.get("range", {}).get("start", {})
        line = int(start.get("line", 0)) + 1
        col = int(start.get("character", 0)) + 1
        msg = str(d.get("message", ""))
        out.append((line, col, sev, msg))
    out.sort()
    return out


def normalize_batch_diags(payload: dict[str, Any]) -> list[NormDiag]:
    out: list[NormDiag] = []
    for d in payload.get("diagnostics", []):
        sev = str(d.get("severity", "error")).lower()
        if sev == "note":
            continue
        span = d.get("span", {})
        line = int(span.get("line", 1))
        col = int(span.get("col", 1))
        msg = str(d.get("message", ""))
        out.append((line, col, sev, msg))
    out.sort()
    return out


def diff_norm_diags(
    lsp_diags: list[NormDiag], batch_diags: list[NormDiag]
) -> tuple[list[NormDiag], list[NormDiag]]:
    lsp_rem = list(lsp_diags)
    only_batch: list[NormDiag] = []
    for item in batch_diags:
        if item in lsp_rem:
            lsp_rem.remove(item)
        else:
            only_batch.append(item)
    return (lsp_rem, only_batch)


# ---------------------------------------------------------------------------
# Stdio JSON-RPC LSP Client
# ---------------------------------------------------------------------------


class LspClientError(RuntimeError):
    pass


class LspClient:
    def __init__(
        self,
        lsp_bin: pathlib.Path,
        include_roots: list[pathlib.Path],
        cache_dir: str = "",
        timeout: float = 15.0,
    ) -> None:
        self.lsp_bin = lsp_bin
        self.include_roots = include_roots
        self.cache_dir = cache_dir
        self.timeout = timeout
        self._next_id = 1
        self._buf = bytearray()
        self._stderr_lines: list[str] = []
        self._proc: subprocess.Popen[bytes] | None = None
        self._stderr_thread: threading.Thread | None = None
        self.published: dict[str, list[dict[str, Any]]] = {}
        self.published_versions: dict[str, int | None] = {}
        self.publish_counts: dict[str, int] = {}

    def start(self, root_uri: str | None = None) -> None:
        cmd = [str(self.lsp_bin)]
        for root in self.include_roots:
            cmd.extend(["-I", str(root)])
        if self.cache_dir:
            cmd.extend(["--cache-dir", self.cache_dir])
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=str(REPO_ROOT),
        )
        assert self._proc.stderr is not None

        def _drain_stderr(pipe: Any) -> None:
            for raw in iter(pipe.readline, b""):
                self._stderr_lines.append(raw.decode("utf-8", errors="replace").rstrip("\n"))

        self._stderr_thread = threading.Thread(
            target=_drain_stderr, args=(self._proc.stderr,), daemon=True
        )
        self._stderr_thread.start()

        params: dict[str, Any] = {"processId": os.getpid(), "capabilities": {}}
        if root_uri is not None:
            params["rootUri"] = root_uri
        resp = self.request("initialize", params)
        if "error" in resp:
            raise LspClientError(f"initialize failed: {resp['error']}")
        self.notify("initialized", {})

    def _send(self, msg: dict[str, Any]) -> None:
        if self._proc is None or self._proc.stdin is None:
            raise LspClientError("LSP process not running")
        body = json.dumps(msg, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        frame = f"Content-Length: {len(body)}\r\n\r\n".encode("ascii") + body
        try:
            self._proc.stdin.write(frame)
            self._proc.stdin.flush()
        except BrokenPipeError as exc:
            rc = self._proc.poll()
            raise LspClientError(
                f"Broken pipe writing to {self.lsp_bin} (rc={rc}): {self.stderr_tail()}"
            ) from exc

    def _read_exact_until(self, min_len: int, deadline: float) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        fd = self._proc.stdout.fileno()
        while len(self._buf) < min_len:
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise LspClientError(f"Timed out waiting for LSP output: {self.stderr_tail()}")
            ready, _, _ = select.select([fd], [], [], rem)
            if not ready:
                raise LspClientError(f"Timed out waiting for LSP output: {self.stderr_tail()}")
            chunk = os.read(fd, 65536)
            if not chunk:
                rc = self._proc.poll()
                raise LspClientError(f"Unexpected EOF from LSP (rc={rc}): {self.stderr_tail()}")
            self._buf.extend(chunk)

    def _read_message(self, deadline: float) -> dict[str, Any]:
        assert self._proc is not None and self._proc.stdout is not None
        fd = self._proc.stdout.fileno()
        while True:
            sep_idx = self._buf.find(b"\r\n\r\n")
            if sep_idx != -1:
                header_bytes = bytes(self._buf[:sep_idx])
                content_len: int | None = None
                for line in header_bytes.split(b"\r\n"):
                    parts = line.split(b":", 1)
                    if len(parts) == 2 and parts[0].strip().lower() == b"content-length":
                        content_len = int(parts[1].strip())
                if content_len is None:
                    raise LspClientError(f"Missing Content-Length header: {header_bytes!r}")
                body_start = sep_idx + 4
                body_end = body_start + content_len
                self._read_exact_until(body_end, deadline)
                body = bytes(self._buf[body_start:body_end])
                del self._buf[:body_end]
                return json.loads(body.decode("utf-8"))

            rem = deadline - time.monotonic()
            if rem <= 0:
                raise LspClientError(f"Timed out reading LSP header: {self.stderr_tail()}")
            ready, _, _ = select.select([fd], [], [], rem)
            if not ready:
                raise LspClientError(f"Timed out reading LSP header: {self.stderr_tail()}")
            chunk = os.read(fd, 65536)
            if not chunk:
                rc = self._proc.poll()
                raise LspClientError(f"Unexpected EOF reading LSP header (rc={rc}): {self.stderr_tail()}")
            self._buf.extend(chunk)

    def _handle_notification(self, msg: dict[str, Any]) -> None:
        if msg.get("method") == "textDocument/publishDiagnostics":
            params = msg.get("params", {})
            uri = str(params.get("uri", ""))
            diags = list(params.get("diagnostics", []))
            ver = params.get("version")
            self.published[uri] = diags
            self.published_versions[uri] = ver
            self.publish_counts[uri] = self.publish_counts.get(uri, 0) + 1

    def notify(self, method: str, params: dict[str, Any]) -> None:
        self._send({"jsonrpc": "2.0", "method": method, "params": params})

    def request(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        req_id = self._next_id
        self._next_id += 1
        self._send({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params})
        deadline = time.monotonic() + self.timeout
        while True:
            msg = self._read_message(deadline)
            if "id" in msg and msg["id"] == req_id:
                return msg
            if "method" in msg and "id" not in msg:
                self._handle_notification(msg)

    def sync_barrier(self) -> None:
        """Guarantee prior notifications have been processed & published by mo-lsp-v4."""
        # `LspServerV4.run_stdio` awaits each frame synchronously via `spawn_blocking`,
        # so a cheap unknown method returns `-32601` strictly after prior publishDiagnostics.
        _ = self.request("$/sync", {})

    def stderr_tail(self, limit: int = 12) -> str:
        return " | ".join(self._stderr_lines[-limit:])

    def close(self) -> int:
        if self._proc is None:
            return 0
        rc = 0
        try:
            if self._proc.poll() is None:
                _ = self.request("shutdown", {})
                self.notify("exit", {})
            rc = self._proc.wait(timeout=5.0)
        except Exception:
            self._proc.kill()
            rc = self._proc.wait(timeout=5.0)
        finally:
            if self._stderr_thread is not None:
                self._stderr_thread.join(timeout=1.0)
            self._proc = None
        return rc


# ---------------------------------------------------------------------------
# Batch Checker Invocation
# ---------------------------------------------------------------------------


def run_batch_check(
    check_bin: pathlib.Path,
    target_path: pathlib.Path,
    include_roots: list[pathlib.Path],
    cache_dir: str,
    timeout: float,
) -> tuple[int, dict[str, Any] | None, str]:
    cmd = [str(check_bin), "--output-format", "json"]
    for root in include_roots:
        cmd.extend(["-I", str(root)])
    if cache_dir:
        cmd.extend(["--cache-dir", cache_dir])
    cmd.append(str(target_path))
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return (-999, None, "batch timeout")
    if proc.returncode not in (0, 1):
        return (proc.returncode, None, proc.stderr.strip() or proc.stdout.strip())
    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        return (proc.returncode, None, f"invalid JSON: {exc}: {proc.stdout[:200]!r}")
    return (proc.returncode, payload, proc.stderr.strip())


# ---------------------------------------------------------------------------
# Git History & Synthetic Edit Sequence Builders
# ---------------------------------------------------------------------------


@dataclass
class EditStep:
    label: str
    new_text: str
    edits: list[dict[str, Any]]  # empty for initial didOpen


@dataclass
class ReplaySequence:
    group: str
    source_name: str
    include_roots: list[pathlib.Path]
    initial_text: str
    steps: list[EditStep] = field(default_factory=list)
    is_git_history: bool = False


def collect_git_histories(
    repo_dir: pathlib.Path,
    path_filters: list[str],
    max_commits: int = 25,
    max_bytes: int = 90_000,
) -> list[tuple[str, list[tuple[str, str]]]]:
    """Return [(rel_path, [(commit_sha, content), ...] oldest..newest)] for files with >=2 commits."""
    if not (repo_dir / ".git").exists():
        return []
    cmd = [
        "git",
        "-C",
        str(repo_dir),
        "log",
        f"-n{max_commits}",
        "--name-only",
        "--pretty=format:__COMMIT__:%H",
        "--",
        *path_filters,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not proc.stdout.strip():
        return []

    file_commits: dict[str, list[str]] = {}
    cur_commit = ""
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("__COMMIT__:"):
            cur_commit = line.split(":", 1)[1]
            continue
        if not line.endswith(".mojo") or not cur_commit:
            continue
        revs = file_commits.setdefault(line, [])
        if cur_commit not in revs:
            revs.append(cur_commit)

    histories: list[tuple[str, list[tuple[str, str]]]] = []
    for rel_path in sorted(file_commits.keys()):
        revs = list(reversed(file_commits[rel_path]))  # oldest -> newest
        if len(revs) < 2:
            continue
        snapshots: list[tuple[str, str]] = []
        for sha in revs:
            show = subprocess.run(
                ["git", "-C", str(repo_dir), "show", f"{sha}:{rel_path}"],
                capture_output=True,
                check=False,
            )
            if show.returncode != 0:
                continue
            if len(show.stdout) > max_bytes:
                snapshots = []
                break
            try:
                txt = show.stdout.decode("utf-8")
            except UnicodeDecodeError:
                snapshots = []
                break
            if snapshots and snapshots[-1][1] == txt:
                continue
            snapshots.append((sha[:7], txt))
        if len(snapshots) >= 2:
            histories.append((rel_path, snapshots))
    return histories


def generate_synthetic_edits(
    base_text: str, rng: random.Random, num_edits: int
) -> list[EditStep]:
    """Generate deterministic multi-edit sequence mixing valid, invalid, unicode, and fix edits."""
    cur = base_text
    steps: list[EditStep] = []
    snippets = [
        "# fuzz edit comment 🔥 café\n",
        "def _fuzz_ok(x: Int) -> Int:\n    return x + 1\n",
        "def _fuzz_missing_ret() -> Int:\n    var _k = 10\n",
        "def _fuzz_bad_type() -> Int:\n    var _s: Int = \"oops\"\n    return _s\n",
        "def _fuzz_empty_match(b: Bool):\n    match b:\n        case True:\n            pass\n",
        "def _fuzz_broken_paren(:\n    pass\n",
        "alias _FUZZ_CONST = 42\n",
        "def _fuzz_unicode_str() -> String:\n    return \"héllo 🚀 world\"\n",
    ]
    inserted_blocks: list[str] = []

    for i in range(num_edits):
        roll = rng.randrange(6)
        if roll < 3 or not inserted_blocks:
            # Append a deterministic snippet (valid, error, missing return, match, unicode, syntax error).
            snip = rng.choice(snippets)
            lines = split_lines_keepends(cur)
            if lines and not (lines[-1].endswith("\n") or lines[-1].endswith("\r")):
                ins = "\n" + snip
            else:
                ins = snip
            s_line, s_char = line_col_utf16_end(lines)
            edits = [
                {
                    "range": {
                        "start": {"line": s_line, "character": s_char},
                        "end": {"line": s_line, "character": s_char},
                    },
                    "text": ins,
                }
            ]
            nxt = apply_lsp_edits(cur, edits)
            inserted_blocks.append(ins)
            label = f"synth_append_{i}"
        elif roll == 3:
            # Modify an existing line (insert/replace a short comment with UTF-16 chars).
            lines = split_lines_keepends(cur)
            if not lines:
                continue
            li = rng.randrange(len(lines))
            line_txt = lines[li]
            # Preserve leading indentation and line ending.
            eol = ""
            if line_txt.endswith("\r\n"):
                eol = "\r\n"
                body = line_txt[:-2]
            elif line_txt.endswith("\n") or line_txt.endswith("\r"):
                eol = line_txt[-1]
                body = line_txt[:-1]
            else:
                body = line_txt
            new_body = body + "  # 🔥" if "#" not in body else body.split("#", 1)[0].rstrip()
            edits = [
                {
                    "range": {
                        "start": {"line": li, "character": 0},
                        "end": {"line": li, "character": utf16_len(body)},
                    },
                    "text": new_body,
                }
            ]
            nxt = apply_lsp_edits(cur, edits)
            label = f"synth_comment_{i}_L{li + 1}"
            _ = eol
        elif roll == 4:
            # Multi-change array: append a valid alias AND replace a previous fuzz block if present.
            lines = split_lines_keepends(cur)
            s_line, s_char = line_col_utf16_end(lines)
            add_txt = ("\n" if lines and not lines[-1].endswith("\n") else "") + f"comptime _FUZZ_MULTI_{i} = {i}\n"
            edits = [
                {
                    "range": {
                        "start": {"line": s_line, "character": s_char},
                        "end": {"line": s_line, "character": s_char},
                    },
                    "text": add_txt,
                }
            ]
            if len(lines) >= 2:
                edits.append(
                    {
                        "range": {
                            "start": {"line": 0, "character": 0},
                            "end": {"line": 0, "character": 0},
                        },
                        "text": f"# multi-top-{i} αβγ\n",
                    }
                )
            nxt = apply_lsp_edits(cur, edits)
            label = f"synth_multi_{i}"
        else:
            # Revert/delete back to base_text via minimal incremental diff.
            edits = compute_lsp_edits(cur, base_text)
            nxt = base_text
            inserted_blocks.clear()
            label = f"synth_revert_{i}"

        if nxt == cur:
            continue
        steps.append(EditStep(label=label, new_text=nxt, edits=edits))
        cur = nxt

    return steps


def build_sequences(
    rng: random.Random, target_steps: int, smoke: bool
) -> tuple[list[ReplaySequence], dict[str, int]]:
    sequences: list[ReplaySequence] = []
    meta = {
        "mo_lsp_git_files_available": 0,
        "modular_git_files_available": 0,
        "mo_lsp_git_sequences": 0,
        "modular_git_sequences": 0,
        "synthetic_sequences": 0,
    }

    mo_v4_roots = [REPO_ROOT / "src", REPO_ROOT / "third_party" / "perno"]
    mo_check_roots = [REPO_ROOT / "src"]
    stdlib_roots = [MODULAR_DIR / "Mojo" / "stdlib"]

    # 1. Real git commit histories from mo-lsp (src/mo_check and src/mo_v4)
    mo_lsp_hist = collect_git_histories(
        REPO_ROOT,
        ["src/mo_check", "src/mo_v4"],
        max_commits=25,
        max_bytes=55_000 if smoke else 120_000,
    )
    meta["mo_lsp_git_files_available"] = len(mo_lsp_hist)
    rng.shuffle(mo_lsp_hist)
    # Prefer smaller files first in --smoke so CI finishes quickly.
    if smoke:
        mo_lsp_hist.sort(key=lambda item: max(len(txt) for _, txt in item[1]))

    # 2. Real git commit histories from /home/antigravity/deps/modular (if >1 commit)
    mod_hist = collect_git_histories(
        MODULAR_DIR,
        ["Mojo/stdlib", "Mojo/test/mojo-parser"],
        max_commits=25,
        max_bytes=55_000 if smoke else 120_000,
    )
    meta["modular_git_files_available"] = len(mod_hist)
    rng.shuffle(mod_hist)

    steps_budget = target_steps
    # Reserve ~half of the step budget for git replays (if available) and ~half for synthetic sequences.
    git_budget = max(4, steps_budget // 2) if (mo_lsp_hist or mod_hist) else 0
    git_used = 0

    for rel_path, snapshots in mo_lsp_hist:
        if git_used >= git_budget:
            break
        roots = mo_v4_roots if rel_path.startswith("src/mo_v4/") else mo_check_roots
        group = "mo_v4" if rel_path.startswith("src/mo_v4/") else "mo_check"
        seq = ReplaySequence(
            group=group,
            source_name=f"mo-lsp:{rel_path}",
            include_roots=roots,
            initial_text=snapshots[0][1],
            is_git_history=True,
        )
        prev = snapshots[0][1]
        for sha, txt in snapshots[1:]:
            edits = compute_lsp_edits(prev, txt)
            seq.steps.append(EditStep(label=f"commit_{sha}", new_text=txt, edits=edits))
            prev = txt
            git_used += 1
            if git_used >= git_budget:
                break
        if seq.steps:
            sequences.append(seq)
            meta["mo_lsp_git_sequences"] += 1

    for rel_path, snapshots in mod_hist:
        if git_used >= git_budget:
            break
        seq = ReplaySequence(
            group="stdlib",
            source_name=f"modular:{rel_path}",
            include_roots=stdlib_roots,
            initial_text=snapshots[0][1],
            is_git_history=True,
        )
        prev = snapshots[0][1]
        for sha, txt in snapshots[1:]:
            edits = compute_lsp_edits(prev, txt)
            seq.steps.append(EditStep(label=f"commit_{sha}", new_text=txt, edits=edits))
            prev = txt
            git_used += 1
            if git_used >= git_budget:
                break
        if seq.steps:
            sequences.append(seq)
            meta["modular_git_sequences"] += 1

    # 3. Deterministic synthetic multi-edit sequences on real files from Mojo/stdlib and src/mo_v4.
    synth_candidates: list[tuple[str, str, list[pathlib.Path], pathlib.Path]] = []
    stdlib_dir = MODULAR_DIR / "Mojo" / "stdlib" / "std" / "builtin"
    if stdlib_dir.is_dir():
        for p in sorted(stdlib_dir.glob("*.mojo")):
            if 200 <= p.stat().st_size <= (20_000 if smoke else 60_000):
                synth_candidates.append(("stdlib", f"stdlib:{p.name}", stdlib_roots, p))

    mo_v4_dir = REPO_ROOT / "src" / "mo_v4"
    if mo_v4_dir.is_dir():
        for p in sorted(mo_v4_dir.rglob("*.mojo")):
            if 200 <= p.stat().st_size <= (20_000 if smoke else 60_000):
                rel = p.relative_to(REPO_ROOT).as_posix()
                synth_candidates.append(("mo_v4", f"mo_v4:{rel}", mo_v4_roots, p))

    # Balance sampling between stdlib and mo_v4.
    std_cands = [c for c in synth_candidates if c[0] == "stdlib"]
    v4_cands = [c for c in synth_candidates if c[0] == "mo_v4"]
    rng.shuffle(std_cands)
    rng.shuffle(v4_cands)
    interleaved: list[tuple[str, str, list[pathlib.Path], pathlib.Path]] = []
    for i in range(max(len(std_cands), len(v4_cands))):
        if i < len(std_cands):
            interleaved.append(std_cands[i])
        if i < len(v4_cands):
            interleaved.append(v4_cands[i])

    synth_remaining = max(0, target_steps - git_used)
    per_file_edits = 4 if smoke else 6
    for group, name, roots, path in interleaved:
        if synth_remaining <= 0:
            break
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        n_edits = min(per_file_edits, synth_remaining)
        steps = generate_synthetic_edits(text, rng, n_edits)
        if not steps:
            continue
        sequences.append(
            ReplaySequence(
                group=group,
                source_name=name,
                include_roots=roots,
                initial_text=text,
                steps=steps,
                is_git_history=False,
            )
        )
        synth_remaining -= len(steps)
        meta["synthetic_sequences"] += 1

    return (sequences, meta)


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Incremental LSP vs fresh batch mo-check-v4 equivalence fuzzer"
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
    parser.add_argument(
        "--steps",
        type=int,
        default=0,
        help="Total edit steps to replay (default: 16 in --smoke, 50 otherwise)",
    )
    parser.add_argument("--smoke", action="store_true", help="Fast CI smoke mode")
    parser.add_argument(
        "--skip-unit",
        action="store_true",
        help="Skip running tools/v4_test.py --filter test_query_db",
    )
    parser.add_argument("--lsp-bin", default="bin/mo-lsp-v4", help="Path to mo-lsp-v4 binary")
    parser.add_argument("--check-bin", default="bin/mo-check-v4", help="Path to mo-check-v4 binary")
    parser.add_argument("--cache-dir", default="", help="Override BaseImage cache directory")
    parser.add_argument("--timeout", type=float, default=15.0, help="Per-request/run timeout (s)")
    parser.add_argument("--json-out", default="", help="Optional path to write JSON report")
    parser.add_argument("--max-failures", type=int, default=10, help="Max mismatches printed in detail")
    args = parser.parse_args()

    t0 = time.monotonic()
    rng = random.Random(args.seed)
    target_steps = args.steps if args.steps > 0 else (16 if args.smoke else 50)

    lsp_bin = (REPO_ROOT / args.lsp_bin).resolve() if not pathlib.Path(args.lsp_bin).is_absolute() else pathlib.Path(args.lsp_bin)
    check_bin = (REPO_ROOT / args.check_bin).resolve() if not pathlib.Path(args.check_bin).is_absolute() else pathlib.Path(args.check_bin)

    if not lsp_bin.is_file():
        print(f"ERROR: LSP binary not found: {lsp_bin}", file=sys.stderr)
        return 2
    if not check_bin.is_file():
        print(f"ERROR: checker binary not found: {check_bin}", file=sys.stderr)
        return 2

    sequences, meta = build_sequences(rng, target_steps, args.smoke)
    print(
        f"[inc-batch-fuzz] seed={args.seed} smoke={args.smoke} "
        f"sequences={len(sequences)} "
        f"(mo_lsp_git={meta['mo_lsp_git_sequences']}/{meta['mo_lsp_git_files_available']}, "
        f"modular_git={meta['modular_git_sequences']}/{meta['modular_git_files_available']}, "
        f"synthetic={meta['synthetic_sequences']})"
    )

    # Group sequences by include-root group so each LSP process has matching -I flags.
    by_group: dict[str, list[ReplaySequence]] = {}
    for seq in sequences:
        by_group.setdefault(seq.group, []).append(seq)

    commits_replayed = 0
    edits_replayed = 0
    opens_checked = 0
    mismatches = 0
    incremental_drift_count = 0
    lsp_vs_batch_diff_count = 0
    crashes = 0
    timeouts = 0
    failure_records: list[dict[str, Any]] = []

    def check_fresh_lsp(
        target_path: pathlib.Path,
        uri: str,
        text: str,
        include_roots: list[pathlib.Path],
    ) -> list[NormDiag] | None:
        fresh = LspClient(lsp_bin, include_roots, args.cache_dir, args.timeout)
        try:
            fresh.start()
            fresh.notify(
                "textDocument/didOpen",
                {
                    "textDocument": {
                        "uri": uri,
                        "languageId": "mojo",
                        "version": 1,
                        "text": text,
                    }
                },
            )
            fresh.sync_barrier()
            raw = fresh.published.get(uri, [])
            return normalize_lsp_diags(raw)
        except Exception:
            return None
        finally:
            fresh.close()

    with tempfile.TemporaryDirectory(prefix="mo_v4_inc_fuzz_") as td:
        td_path = pathlib.Path(td)
        for group_name in sorted(by_group.keys()):
            group_seqs = by_group[group_name]
            roots = group_seqs[0].include_roots
            client = LspClient(lsp_bin, roots, args.cache_dir, args.timeout)
            try:
                client.start()
            except LspClientError as exc:
                crashes += 1
                failure_records.append(
                    {"kind": "lsp_start_error", "group": group_name, "detail": str(exc)}
                )
                print(f"FAIL start LSP ({group_name}): {exc}", file=sys.stderr)
                continue

            try:
                for seq_idx, seq in enumerate(group_seqs):
                    tmp_file = td_path / f"{group_name}_{seq_idx}.mojo"
                    uri = tmp_file.resolve().as_uri()
                    cur_text = seq.initial_text
                    tmp_file.write_text(cur_text, encoding="utf-8")

                    def verify_step(step_label: str, is_open: bool, version: int) -> None:
                        nonlocal mismatches, crashes, timeouts, opens_checked
                        nonlocal incremental_drift_count, lsp_vs_batch_diff_count
                        if is_open:
                            opens_checked += 1
                        try:
                            client.sync_barrier()
                        except LspClientError as exc:
                            if "Timed out" in str(exc):
                                timeouts += 1
                            else:
                                crashes += 1
                            failure_records.append(
                                {
                                    "kind": "lsp_error",
                                    "source": seq.source_name,
                                    "step": step_label,
                                    "detail": str(exc),
                                }
                            )
                            return

                        lsp_raw = client.published.get(uri, [])
                        lsp_norm = normalize_lsp_diags(lsp_raw)

                        rc, batch_json, batch_err = run_batch_check(
                            check_bin, tmp_file, roots, args.cache_dir, args.timeout
                        )
                        if rc == -999:
                            timeouts += 1
                            failure_records.append(
                                {
                                    "kind": "batch_timeout",
                                    "source": seq.source_name,
                                    "step": step_label,
                                }
                            )
                            return
                        if batch_json is None:
                            crashes += 1
                            failure_records.append(
                                {
                                    "kind": "batch_error",
                                    "source": seq.source_name,
                                    "step": step_label,
                                    "rc": rc,
                                    "detail": batch_err,
                                }
                            )
                            return

                        batch_norm = normalize_batch_diags(batch_json)
                        if lsp_norm != batch_norm:
                            mismatches += 1
                            only_lsp, only_batch = diff_norm_diags(lsp_norm, batch_norm)
                            fresh_norm = check_fresh_lsp(tmp_file, uri, cur_text, roots)
                            if fresh_norm is not None and fresh_norm != lsp_norm:
                                classification = "INCREMENTAL_STATE_DRIFT"
                                incremental_drift_count += 1
                            else:
                                classification = "LSP_VS_BATCH_DIFF"
                                lsp_vs_batch_diff_count += 1
                            rec = {
                                "kind": classification,
                                "source": seq.source_name,
                                "step": step_label,
                                "version": version,
                                "is_open": is_open,
                                "lsp_count": len(lsp_norm),
                                "batch_count": len(batch_norm),
                                "only_in_lsp": [list(x) for x in only_lsp[:8]],
                                "only_in_batch": [list(x) for x in only_batch[:8]],
                                "fresh_lsp_matches_inc": (fresh_norm == lsp_norm) if fresh_norm is not None else None,
                            }
                            failure_records.append(rec)
                            if len(failure_records) <= args.max_failures:
                                print(
                                    f"MISMATCH [{classification}] {seq.source_name} @ {step_label} "
                                    f"(v{version}, lsp={len(lsp_norm)}, batch={len(batch_norm)})"
                                )
                                if only_lsp:
                                    print(f"  only_in_lsp:   {only_lsp[:4]}")
                                if only_batch:
                                    print(f"  only_in_batch: {only_batch[:4]}")

                    # Initial didOpen
                    version = 1
                    client.notify(
                        "textDocument/didOpen",
                        {
                            "textDocument": {
                                "uri": uri,
                                "languageId": "mojo",
                                "version": version,
                                "text": cur_text,
                            }
                        },
                    )
                    verify_step("didOpen", is_open=True, version=version)

                    # Incremental didChange sequence
                    for st in seq.steps:
                        version += 1
                        cur_text = st.new_text
                        tmp_file.write_text(cur_text, encoding="utf-8")
                        client.notify(
                            "textDocument/didChange",
                            {
                                "textDocument": {"uri": uri, "version": version},
                                "contentChanges": st.edits,
                            },
                        )
                        edits_replayed += 1
                        if seq.is_git_history:
                            commits_replayed += 1
                        verify_step(st.label, is_open=False, version=version)
                        if crashes or timeouts:
                            break

                    try:
                        client.notify("textDocument/didClose", {"textDocument": {"uri": uri}})
                        client.sync_barrier()
                    except LspClientError:
                        pass
                    if crashes or timeouts:
                        break
            finally:
                exit_rc = client.close()
                if exit_rc != 0:
                    crashes += 1
                    failure_records.append(
                        {
                            "kind": "lsp_nonzero_exit",
                            "group": group_name,
                            "rc": exit_rc,
                            "stderr": client.stderr_tail(),
                        }
                    )

    # Verify query_db debug_reverify unit suite unless skipped.
    query_db_ok: bool | None = None
    query_db_wall = 0.0
    if not args.skip_unit:
        t_q = time.monotonic()
        qproc = subprocess.run(
            [sys.executable, str(REPO_ROOT / "tools" / "v4_test.py"), "--filter", "test_query_db"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
        query_db_wall = time.monotonic() - t_q
        query_db_ok = qproc.returncode == 0
        status = "PASS" if query_db_ok else f"FAIL (rc={qproc.returncode})"
        print(f"[query_db debug_reverify] {status} ({query_db_wall:.2f}s)")
        if not query_db_ok:
            if qproc.stdout:
                sys.stdout.write(qproc.stdout[-2000:])
            if qproc.stderr:
                sys.stderr.write(qproc.stderr[-2000:])

    wall = time.monotonic() - t0
    summary = {
        "seed": args.seed,
        "smoke": args.smoke,
        "sequences": len(sequences),
        "opens_checked": opens_checked,
        "commits_replayed": commits_replayed,
        "edits_replayed": edits_replayed,
        "mismatches": mismatches,
        "incremental_state_drift": incremental_drift_count,
        "lsp_vs_batch_diff": lsp_vs_batch_diff_count,
        "crashes": crashes,
        "timeouts": timeouts,
        "query_db_debug_reverify_pass": query_db_ok,
        "query_db_wall_s": round(query_db_wall, 3),
        "wall_s": round(wall, 3),
        "meta": meta,
        "failures": failure_records,
    }

    print(
        f"[inc-batch-fuzz] SUMMARY commits_replayed={commits_replayed} "
        f"opens={opens_checked} edits_replayed={edits_replayed} "
        f"mismatches={mismatches} (inc_drift={incremental_drift_count}, "
        f"lsp_vs_batch={lsp_vs_batch_diff_count}) "
        f"crashes={crashes} timeouts={timeouts} "
        f"query_db={query_db_ok if query_db_ok is not None else 'skipped'} "
        f"wall={wall:.2f}s"
    )

    if args.json_out:
        out_path = pathlib.Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    ok = (
        mismatches == 0
        and crashes == 0
        and timeouts == 0
        and (query_db_ok is not False)
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
