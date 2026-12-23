#!/usr/bin/env python3
"""Parse and replay LLVM-lit `mojo-lsp-server` transcripts over stdio JSON-RPC."""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import json
import math
import os
import re
import select
import shlex
import shutil
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

try:
    from v4_layer_cache import resolve_mojo_env
except ImportError:  # pragma: no cover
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
        raise RuntimeError("unable to locate mojo binary")


DEFAULT_MODULAR_DIR = os.environ.get("MO_V4_MODULAR_DIR", "/home/antigravity/deps/modular")
DEFAULT_TESTS_SUBPATH = Path("Mojo/test/mojo-lsp-server")

SPLIT_RE = re.compile(r"^\s*(?://|#)\s*-{5,}\s*$")
DIRECTIVE_RE = re.compile(r"^\s*(?://|#)\s*([A-Z][A-Z0-9_-]*):\s?(.*)$")
CHECK_KIND_RE = re.compile(r"^([A-Z][A-Z0-9_]*?)(?:-(LABEL|NEXT|SAME|NOT|DAG|EMPTY))?$")
FILECHECK_TOKEN_RE = re.compile(r"\{\{(.*?)\}\}")
METHOD_CHECK_RE = re.compile(r'"method"\s*:\s*"([^"]+)"')
URI_CHECK_RE = re.compile(r'"uri"\s*:\s*"([^"]+)"')
CONTENT_LENGTH_RE = re.compile(rb"Content-Length:\s*(\d+)", re.IGNORECASE)


@dataclass
class CheckDirective:
    prefix: str
    kind: str  # CHECK, LABEL, NEXT, SAME, NOT, DAG, EMPTY
    pattern: str
    line_no: int
    block_index: int


@dataclass
class TranscriptBlock:
    index: int
    message: dict[str, Any] | None
    checks: list[CheckDirective] = field(default_factory=list)
    expected_notifications: list[str] = field(default_factory=list)


@dataclass
class ParsedTranscript:
    path: Path
    requires: list[str] = field(default_factory=list)
    xfail: list[str] = field(default_factory=list)
    runs: list[str] = field(default_factory=list)
    expect_nonzero_exit: bool = False
    check_prefixes: list[str] = field(default_factory=lambda: ["CHECK"])
    strict_whitespace: bool = False
    checks_stderr: bool = False
    blocks: list[TranscriptBlock] = field(default_factory=list)
    all_checks: list[CheckDirective] = field(default_factory=list)
    format_kind: str = "lit"  # "lit" or "content-length"


def _extract_filecheck_config(runs: list[str]) -> tuple[list[str], bool, bool, bool]:
    """Return (prefixes, strict_whitespace, expect_nonzero_exit, checks_stderr)."""
    prefixes: list[str] = []
    strict_ws = False
    expect_nonzero = False
    checks_stderr = False

    for raw in runs:
        if re.search(r"\bnot\s+mojo-lsp-server\b", raw):
            expect_nonzero = True
        if re.search(r"2>\s*%t\.err", raw) or re.search(r"FileCheck.*<\s*%t\.err", raw):
            checks_stderr = True
        if "-strict-whitespace" in raw or "--strict-whitespace" in raw:
            strict_ws = True

        # Split compound commands on | and &&
        for seg in re.split(r"\|\||&&|\|", raw):
            if "FileCheck" not in seg:
                continue
            try:
                tokens = shlex.split(seg)
            except ValueError:
                tokens = seg.split()
            found_for_seg: list[str] = []
            i = 0
            while i < len(tokens):
                tok = tokens[i]
                if tok.startswith("--check-prefix="):
                    found_for_seg.append(tok.split("=", 1)[1])
                elif tok.startswith("-check-prefix="):
                    found_for_seg.append(tok.split("=", 1)[1])
                elif tok in ("--check-prefix", "-check-prefix") and i + 1 < len(tokens):
                    found_for_seg.append(tokens[i + 1])
                    i += 1
                elif tok.startswith("--check-prefixes="):
                    found_for_seg.extend(p.strip() for p in tok.split("=", 1)[1].split(",") if p.strip())
                elif tok.startswith("-check-prefixes="):
                    found_for_seg.extend(p.strip() for p in tok.split("=", 1)[1].split(",") if p.strip())
                elif tok in ("--check-prefixes", "-check-prefixes") and i + 1 < len(tokens):
                    found_for_seg.extend(p.strip() for p in tokens[i + 1].split(",") if p.strip())
                    i += 1
                i += 1
            if not found_for_seg:
                found_for_seg = ["CHECK"]
            for p in found_for_seg:
                if p not in prefixes:
                    prefixes.append(p)

    if not prefixes:
        prefixes = ["CHECK"]
    return prefixes, strict_ws, expect_nonzero, checks_stderr


def _parse_content_length_bytes(data: bytes) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    pos = 0
    while pos < len(data):
        sep_idx = data.find(b"\r\n\r\n", pos)
        sep_len = 4
        if sep_idx == -1:
            sep_idx = data.find(b"\n\n", pos)
            sep_len = 2
        if sep_idx == -1:
            break
        header = data[pos:sep_idx]
        m = CONTENT_LENGTH_RE.search(header)
        if not m:
            pos = sep_idx + sep_len
            continue
        length = int(m.group(1))
        body_start = sep_idx + sep_len
        body_end = body_start + length
        body = data[body_start:body_end]
        messages.append(json.loads(body.decode("utf-8")))
        pos = body_end
    return messages


def parse_transcript(path: Path) -> ParsedTranscript:
    raw_bytes = path.read_bytes()
    if raw_bytes.lstrip().startswith(b"Content-Length:"):
        msgs = _parse_content_length_bytes(raw_bytes)
        blocks = [
            TranscriptBlock(index=i, message=m) for i, m in enumerate(msgs)
        ]
        return ParsedTranscript(
            path=path,
            blocks=blocks,
            format_kind="content-length",
        )

    text = raw_bytes.decode("utf-8")
    lines = text.splitlines()

    requires: list[str] = []
    xfail: list[str] = []
    runs: list[str] = []
    raw_blocks: list[list[tuple[int, str]]] = [[]]

    for line_no, line in enumerate(lines, start=1):
        if SPLIT_RE.match(line):
            raw_blocks.append([])
            continue
        m = DIRECTIVE_RE.match(line)
        if m:
            key, val = m.group(1), m.group(2)
            if key == "RUN":
                runs.append(val.strip())
                continue
            if key == "REQUIRES":
                requires.extend(t.strip() for t in val.split(",") if t.strip())
                continue
            if key == "XFAIL":
                xfail.extend(t.strip() for t in val.split(",") if t.strip())
                continue
        raw_blocks[-1].append((line_no, line))

    prefixes, strict_ws, expect_nonzero, checks_stderr = _extract_filecheck_config(runs)
    prefix_set = set(prefixes)

    parsed_blocks: list[TranscriptBlock] = []
    all_checks: list[CheckDirective] = []

    for b_lines in raw_blocks:
        json_lines: list[str] = []
        block_checks: list[CheckDirective] = []
        b_idx = len(parsed_blocks)
        for line_no, line in b_lines:
            stripped = line.lstrip()
            if stripped.startswith("//") or stripped.startswith("#"):
                m = DIRECTIVE_RE.match(line)
                if m:
                    full_key, val = m.group(1), m.group(2)
                    cm = CHECK_KIND_RE.match(full_key)
                    if cm and cm.group(1) in prefix_set:
                        kind = cm.group(2) or "CHECK"
                        cd = CheckDirective(
                            prefix=cm.group(1),
                            kind=kind,
                            pattern=val.strip(),
                            line_no=line_no,
                            block_index=b_idx,
                        )
                        block_checks.append(cd)
                continue
            if stripped:
                json_lines.append(line)

        msg: dict[str, Any] | None = None
        if json_lines:
            payload = "\n".join(json_lines).strip()
            msg = json.loads(payload)

        if msg is None and not block_checks:
            continue

        expected_notifs: list[str] = []
        if msg is None or ("id" not in msg and msg.get("method") != "exit"):
            for cd in block_checks:
                mm = METHOD_CHECK_RE.search(cd.pattern)
                if mm and mm.group(1) not in expected_notifs:
                    expected_notifs.append(mm.group(1))

        parsed_blocks.append(
            TranscriptBlock(
                index=b_idx,
                message=msg,
                checks=block_checks,
                expected_notifications=expected_notifs,
            )
        )
        all_checks.extend(block_checks)

    return ParsedTranscript(
        path=path,
        requires=requires,
        xfail=xfail,
        runs=runs,
        expect_nonzero_exit=expect_nonzero,
        check_prefixes=prefixes,
        strict_whitespace=strict_ws,
        checks_stderr=checks_stderr,
        blocks=parsed_blocks,
        all_checks=all_checks,
        format_kind="lit",
    )


def _substitute_run_template(text: str, test_path: Path, tmp_prefix: Path) -> str:
    return (
        text.replace("%s", str(test_path))
        .replace("%t", str(tmp_prefix))
        .replace("%T", str(tmp_prefix.parent))
    )


def _compile_check_pattern(pattern: str, strict_whitespace: bool) -> re.Pattern[str]:
    """Convert a FileCheck pattern with `{{regex}}` blocks into a Python regex."""
    parts: list[str] = []
    pos = 0
    for m in FILECHECK_TOKEN_RE.finditer(pattern):
        lit = pattern[pos:m.start()]
        if lit:
            parts.append(_escape_literal(lit, strict_whitespace))
        parts.append(f"(?:{m.group(1)})")
        pos = m.end()
    tail = pattern[pos:]
    if tail:
        parts.append(_escape_literal(tail, strict_whitespace))
    return re.compile("".join(parts))


def _escape_literal(text: str, strict_whitespace: bool) -> str:
    if strict_whitespace:
        return re.escape(text)
    chunks = re.split(r"([ \t]+)", text)
    out = []
    for ch in chunks:
        if ch and ch[0] in " \t":
            out.append(r"[ \t]+")
        elif ch:
            out.append(re.escape(ch))
    return "".join(out)


def verify_checks(
    text: str,
    checks: list[CheckDirective],
    prefixes: list[str],
    strict_whitespace: bool,
) -> tuple[bool, list[str]]:
    """Run FileCheck-style verification for every configured prefix."""
    lines = text.splitlines()
    errors: list[str] = []

    for prefix in prefixes:
        p_checks = [c for c in checks if c.prefix == prefix]
        if not p_checks:
            continue

        cur_line = 0
        last_match_col = 0
        last_match_line = -1
        pending_nots: list[CheckDirective] = []

        def check_nots(start_line: int, end_line: int) -> bool:
            nonlocal pending_nots
            ok = True
            for nc in pending_nots:
                rx = _compile_check_pattern(nc.pattern, strict_whitespace)
                for li in range(start_line, min(end_line, len(lines))):
                    if rx.search(lines[li]):
                        errors.append(
                            f"{prefix}-NOT (line {nc.line_no}) matched unexpectedly at "
                            f"output line {li + 1}: {nc.pattern!r}"
                        )
                        ok = False
                        break
            pending_nots = []
            return ok

        i = 0
        while i < len(p_checks):
            cd = p_checks[i]
            if cd.kind == "NOT":
                pending_nots.append(cd)
                i += 1
                continue

            if cd.kind == "DAG":
                dag_group: list[CheckDirective] = []
                while i < len(p_checks) and p_checks[i].kind == "DAG":
                    dag_group.append(p_checks[i])
                    i += 1
                max_end = cur_line
                for dc in dag_group:
                    rx = _compile_check_pattern(dc.pattern, strict_whitespace)
                    found = False
                    for li in range(cur_line, len(lines)):
                        if rx.search(lines[li]):
                            found = True
                            max_end = max(max_end, li + 1)
                            break
                    if not found:
                        errors.append(
                            f"{prefix}-DAG (line {dc.line_no}) not found from output line "
                            f"{cur_line + 1}: {dc.pattern!r}"
                        )
                        return False, errors
                if pending_nots and not check_nots(cur_line, max_end):
                    return False, errors
                cur_line = max_end
                last_match_line = max_end - 1
                continue

            if cd.kind == "EMPTY":
                if cur_line < len(lines) and lines[cur_line] == "":
                    cur_line += 1
                    last_match_line = cur_line - 1
                    last_match_col = 0
                else:
                    actual = lines[cur_line] if cur_line < len(lines) else "<EOF>"
                    errors.append(
                        f"{prefix}-EMPTY (line {cd.line_no}) expected empty line at "
                        f"{cur_line + 1}, got {actual!r}"
                    )
                    return False, errors
                i += 1
                continue

            rx = _compile_check_pattern(cd.pattern, strict_whitespace)

            if cd.kind == "SAME":
                if last_match_line < 0 or last_match_line >= len(lines):
                    errors.append(
                        f"{prefix}-SAME (line {cd.line_no}) has no previous matched line"
                    )
                    return False, errors
                line = lines[last_match_line]
                m = rx.search(line, last_match_col)
                if not m:
                    errors.append(
                        f"{prefix}-SAME (line {cd.line_no}) failed on output line "
                        f"{last_match_line + 1}: expected {cd.pattern!r}, got {line[last_match_col:]!r}"
                    )
                    return False, errors
                last_match_col = m.end()
                i += 1
                continue

            if cd.kind == "NEXT":
                target_li = last_match_line + 1
                if target_li >= len(lines):
                    errors.append(
                        f"{prefix}-NEXT (line {cd.line_no}) reached EOF waiting for {cd.pattern!r}"
                    )
                    return False, errors
                m = rx.search(lines[target_li])
                if not m:
                    errors.append(
                        f"{prefix}-NEXT (line {cd.line_no}) mismatch on output line "
                        f"{target_li + 1}: expected {cd.pattern!r}, got {lines[target_li]!r}"
                    )
                    return False, errors
                last_match_line = target_li
                last_match_col = m.end()
                cur_line = target_li + 1
                i += 1
                continue

            # CHECK or LABEL
            found_li = -1
            found_m = None
            for li in range(cur_line, len(lines)):
                m = rx.search(lines[li])
                if m:
                    found_li = li
                    found_m = m
                    break
            if found_li == -1 or found_m is None:
                errors.append(
                    f"{prefix}{'-LABEL' if cd.kind == 'LABEL' else ''} (line {cd.line_no}) "
                    f"not found from output line {cur_line + 1}: {cd.pattern!r}"
                )
                return False, errors
            if pending_nots and not check_nots(cur_line, found_li):
                return False, errors
            last_match_line = found_li
            last_match_col = found_m.end()
            cur_line = found_li + 1
            i += 1

        if pending_nots and not check_nots(cur_line, len(lines)):
            return False, errors

    return True, errors


def _format_lsp_message(msg: dict[str, Any]) -> str:
    body = json.dumps(msg, indent=2, sort_keys=True)
    body_bytes = body.encode("utf-8")
    return f"Content-Length: {len(body_bytes)}\r\n\r\n{body}\n"


def _frame_lsp_message(msg: dict[str, Any]) -> bytes:
    body = json.dumps(msg, separators=(",", ":")).encode("utf-8")
    return f"Content-Length: {len(body)}\r\n\r\n".encode("ascii") + body


class StdioLspClient:
    """Interactive stdio JSON-RPC client with buffered non-blocking framing."""

    def __init__(self, cmd: list[str], env: dict[str, str], cwd: Path) -> None:
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            cwd=cwd,
        )
        assert self.proc.stdin is not None
        assert self.proc.stdout is not None
        assert self.proc.stderr is not None
        self._stdout_fd = self.proc.stdout.fileno()
        self._buf = bytearray()
        self._stderr_chunks: list[bytes] = []
        self._stderr_thread = threading.Thread(target=self._drain_stderr, daemon=True)
        self._stderr_thread.start()

    def _drain_stderr(self) -> None:
        assert self.proc.stderr is not None
        while True:
            chunk = self.proc.stderr.read(4096)
            if not chunk:
                break
            self._stderr_chunks.append(chunk)

    def send(self, msg: dict[str, Any]) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(_frame_lsp_message(msg))
        self.proc.stdin.flush()

    def close_stdin(self) -> None:
        if self.proc.stdin and not self.proc.stdin.closed:
            try:
                self.proc.stdin.close()
            except OSError:
                pass

    def _fill(self, deadline: float) -> bool:
        rem = deadline - time.monotonic()
        if rem <= 0:
            return False
        ready, _, _ = select.select([self._stdout_fd], [], [], rem)
        if not ready:
            return False
        chunk = os.read(self._stdout_fd, 65536)
        if not chunk:
            return False
        self._buf.extend(chunk)
        return True

    def read_message(self, timeout: float) -> dict[str, Any] | None:
        deadline = time.monotonic() + timeout
        while True:
            sep_idx = self._buf.find(b"\r\n\r\n")
            sep_len = 4
            if sep_idx == -1:
                sep_idx = self._buf.find(b"\n\n")
                sep_len = 2
            if sep_idx != -1:
                header = bytes(self._buf[:sep_idx])
                m = CONTENT_LENGTH_RE.search(header)
                if not m:
                    del self._buf[:sep_idx + sep_len]
                    continue
                length = int(m.group(1))
                total_needed = sep_idx + sep_len + length
                while len(self._buf) < total_needed:
                    if not self._fill(deadline):
                        return None
                body = bytes(self._buf[sep_idx + sep_len:total_needed])
                del self._buf[:total_needed]
                return json.loads(body.decode("utf-8"))
            if not self._fill(deadline):
                return None

    def wait_exit(self, timeout: float) -> int:
        try:
            rc = self.proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            self.proc.terminate()
            try:
                rc = self.proc.wait(timeout=1.5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                rc = self.proc.wait(timeout=1.5)
        self._stderr_thread.join(timeout=1.0)
        return rc

    def stderr_text(self) -> str:
        return b"".join(self._stderr_chunks).decode("utf-8", errors="replace")


def replay_transcript(
    transcript: ParsedTranscript,
    bin_path: str,
    env: dict[str, str],
    cwd: Path,
    *,
    timeout: float = 10.0,
    notify_timeout: float = 5.0,
    extra_args: list[str] | None = None,
    include_disabled: bool = False,
    strict_exit: bool = True,
) -> dict[str, Any]:
    name = transcript.path.name
    if "disabled" in transcript.requires and not include_disabled:
        return {
            "test": name,
            "path": str(transcript.path),
            "status": "skip",
            "reason": "REQUIRES: disabled",
            "latencies": [],
            "messages_sent": 0,
            "messages_received": 0,
            "errors": [],
        }

    cmd = [bin_path] + (extra_args or [])
    received: list[dict[str, Any]] = []
    latencies: list[dict[str, Any]] = []
    sent_count = 0
    errors: list[str] = []

    with tempfile.TemporaryDirectory(prefix="mo_lsp_replay_") as tmp_dir:
        tmp_prefix = Path(tmp_dir) / "out"
        client = StdioLspClient(cmd, env=env, cwd=cwd)
        sent_exit = False
        try:
            # Special case: EOF test (no JSON-RPC messages).
            if not any(b.message is not None for b in transcript.blocks):
                client.close_stdin()
            else:
                pending_notifs: list[dict[str, Any]] = []
                for block in transcript.blocks:
                    msg = block.message
                    if msg is None:
                        continue
                    msg_text = _substitute_run_template(
                        json.dumps(msg), transcript.path, tmp_prefix
                    )
                    msg = json.loads(msg_text)

                    method = str(msg.get("method", "<unknown>"))
                    is_request = "id" in msg and "method" in msg
                    t0 = time.perf_counter()
                    try:
                        client.send(msg)
                    except BrokenPipeError:
                        errors.append(f"broken pipe sending {method} (block {block.index})")
                        break
                    sent_count += 1

                    if method == "exit":
                        sent_exit = True
                        break

                    if is_request:
                        req_id = msg["id"]
                        deadline = time.monotonic() + timeout
                        got_reply = False
                        while time.monotonic() < deadline:
                            rem = max(0.05, deadline - time.monotonic())
                            resp = client.read_message(rem)
                            if resp is None:
                                break
                            received.append(resp)
                            if "id" in resp and "method" not in resp and resp["id"] == req_id:
                                got_reply = True
                                break
                            if "method" in resp and "id" not in resp:
                                pending_notifs.append(resp)
                        elapsed_ms = (time.perf_counter() - t0) * 1000.0
                        latencies.append({
                            "method": method,
                            "ms": round(elapsed_ms, 3),
                            "ok": got_reply,
                        })
                        if not got_reply:
                            errors.append(
                                f"timeout waiting for response to {method} (id={req_id})"
                            )
                            break
                    elif block.expected_notifications:
                        needed = set(block.expected_notifications)
                        for pn in pending_notifs:
                            needed.discard(pn.get("method"))
                        pending_notifs.clear()
                        deadline = time.monotonic() + notify_timeout
                        while needed and time.monotonic() < deadline:
                            rem = max(0.05, deadline - time.monotonic())
                            resp = client.read_message(rem)
                            if resp is None:
                                break
                            received.append(resp)
                            needed.discard(resp.get("method"))
                        elapsed_ms = (time.perf_counter() - t0) * 1000.0
                        latencies.append({
                            "method": f"{method}->notify",
                            "ms": round(elapsed_ms, 3),
                            "ok": not needed,
                        })
                        if needed:
                            errors.append(
                                f"timeout waiting for notification(s) {sorted(needed)} after {method}"
                            )
                client.close_stdin()
        finally:
            if sent_exit:
                rc = client.wait_exit(timeout=timeout)
            else:
                rc = client.wait_exit(timeout=min(timeout, 5.0))
            stderr_out = client.stderr_text()

    stdout_formatted = "".join(_format_lsp_message(m) for m in received)
    if transcript.expect_nonzero_exit:
        if rc == 0 and strict_exit:
            errors.append("expected non-zero exit code, got 0")
    else:
        if rc != 0 and strict_exit:
            errors.append(f"expected exit code 0, got {rc}")

    check_target = stderr_out if transcript.checks_stderr else stdout_formatted
    if transcript.all_checks:
        ok_checks, check_errs = verify_checks(
            check_target,
            transcript.all_checks,
            transcript.check_prefixes,
            transcript.strict_whitespace,
        )
        if not ok_checks:
            errors.extend(check_errs)

    status = "pass" if not errors else "fail"
    return {
        "test": name,
        "path": str(transcript.path),
        "status": status,
        "exit_code": rc,
        "expected_nonzero": transcript.expect_nonzero_exit,
        "messages_sent": sent_count,
        "messages_received": len(received),
        "received": received,
        "latencies": latencies,
        "errors": errors,
        "stderr_tail": stderr_out.splitlines()[-5:] if errors else [],
        "xfail": bool(transcript.xfail),
    }


def _strip_volatile(obj: Any, ignore_keys: set[str]) -> Any:
    if isinstance(obj, dict):
        return {
            k: _strip_volatile(v, ignore_keys)
            for k, v in obj.items()
            if k not in ignore_keys
        }
    if isinstance(obj, list):
        return [_strip_volatile(x, ignore_keys) for x in obj]
    return obj


def diff_sessions(
    candidate_msgs: list[dict[str, Any]],
    baseline_msgs: list[dict[str, Any]],
    ignore_keys: set[str] | None = None,
) -> list[str]:
    ik = ignore_keys or set()
    diffs: list[str] = []
    if len(candidate_msgs) != len(baseline_msgs):
        diffs.append(
            f"message count differs: candidate={len(candidate_msgs)} baseline={len(baseline_msgs)}"
        )
    for idx, (cm, bm) in enumerate(zip(candidate_msgs, baseline_msgs)):
        cs = _strip_volatile(cm, ik)
        bs = _strip_volatile(bm, ik)
        if cs != bs:
            diffs.append(
                f"message[{idx}] differs:\n"
                f"  baseline : {json.dumps(bs, sort_keys=True)[:240]}\n"
                f"  candidate: {json.dumps(cs, sort_keys=True)[:240]}"
            )
    return diffs


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    rank = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return sorted_vals[lo]
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (rank - lo)


def compute_latency_stats(results: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    by_method: dict[str, list[float]] = {}
    all_vals: list[float] = []
    for r in results:
        for lat in r.get("latencies") or []:
            ms = float(lat["ms"])
            by_method.setdefault(lat["method"], []).append(ms)
            all_vals.append(ms)

    stats: dict[str, dict[str, Any]] = {}
    for method in sorted(by_method.keys()):
        vals = sorted(by_method[method])
        stats[method] = {
            "count": len(vals),
            "min_ms": round(vals[0], 3),
            "p50_ms": round(_percentile(vals, 50), 3),
            "p95_ms": round(_percentile(vals, 95), 3),
            "p99_ms": round(_percentile(vals, 99), 3),
            "max_ms": round(vals[-1], 3),
        }
    if all_vals:
        vals = sorted(all_vals)
        stats["__all__"] = {
            "count": len(vals),
            "min_ms": round(vals[0], 3),
            "p50_ms": round(_percentile(vals, 50), 3),
            "p95_ms": round(_percentile(vals, 95), 3),
            "p99_ms": round(_percentile(vals, 99), 3),
            "max_ms": round(vals[-1], 3),
        }
    return stats


def collect_transcripts(args: argparse.Namespace) -> list[Path]:
    if args.paths:
        files: list[Path] = []
        for raw in args.paths:
            p = Path(raw)
            if p.is_dir():
                files.extend(sorted(p.glob("*.test")))
            else:
                files.append(p)
        return files
    tests_dir = Path(args.tests_dir)
    if not tests_dir.is_dir():
        raise FileNotFoundError(f"tests directory not found: {tests_dir}")
    return sorted(tests_dir.glob("*.test"))


def build_parser() -> argparse.ArgumentParser:
    default_tests_dir = Path(DEFAULT_MODULAR_DIR) / DEFAULT_TESTS_SUBPATH
    parser = argparse.ArgumentParser(description="Replay upstream mojo-lsp-server transcripts")
    parser.add_argument(
        "--bin",
        default=None,
        help="LSP server binary path (default: .pixi/envs/default/bin/mojo-lsp-server)",
    )
    parser.add_argument(
        "--baseline-bin",
        default=None,
        help="Optional baseline LSP server binary to diff live responses against",
    )
    parser.add_argument(
        "--tests-dir",
        default=str(default_tests_dir),
        help="Directory of *.test transcripts (default: $MO_V4_MODULAR_DIR/Mojo/test/mojo-lsp-server)",
    )
    parser.add_argument(
        "--paths",
        nargs="+",
        default=None,
        help="Explicit .test transcript file(s) or directory(ies) to replay",
    )
    parser.add_argument("--timeout", type=float, default=10.0, help="Per-request timeout (seconds)")
    parser.add_argument(
        "--notify-timeout",
        type=float,
        default=5.0,
        help="Timeout waiting for expected notifications (seconds)",
    )
    parser.add_argument(
        "--extra-arg",
        action="append",
        default=[],
        help="Extra CLI flag passed to --bin (repeatable)",
    )
    parser.add_argument(
        "--include-disabled",
        action="store_true",
        help="Run tests marked `REQUIRES: disabled`",
    )
    parser.add_argument(
        "--no-strict-exit",
        dest="strict_exit",
        action="store_false",
        default=True,
        help="Do not fail solely on exit code mismatch",
    )
    parser.add_argument("--record", default=None, help="Save live received responses to JSON")
    parser.add_argument("--json-out", default=None, help="Write full report JSON")
    parser.add_argument(
        "--ignore-key",
        action="append",
        default=["version"],
        help="JSON key ignored in --baseline-bin diff (repeatable; default: version)",
    )
    parser.add_argument("--verbose", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    mojo_bin, env = resolve_mojo_env(REPO_ROOT)
    default_lsp = Path(mojo_bin).resolve().parent / "mojo-lsp-server"
    bin_path = args.bin or str(default_lsp)
    if not Path(bin_path).is_file():
        print(f"error: LSP server binary not found: {bin_path}", file=sys.stderr)
        return 1
    if args.baseline_bin and not Path(args.baseline_bin).is_file():
        print(f"error: baseline LSP server binary not found: {args.baseline_bin}", file=sys.stderr)
        return 1

    try:
        files = collect_transcripts(args)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if not files:
        print("error: no transcript files found", file=sys.stderr)
        return 1

    results: list[dict[str, Any]] = []
    recorded: dict[str, Any] = {}
    ignore_keys = set(args.ignore_key or [])

    t_start = time.perf_counter()
    for path in files:
        transcript = parse_transcript(path)
        res = replay_transcript(
            transcript,
            bin_path,
            env=env,
            cwd=REPO_ROOT,
            timeout=args.timeout,
            notify_timeout=args.notify_timeout,
            extra_args=args.extra_arg,
            include_disabled=args.include_disabled,
            strict_exit=args.strict_exit,
        )

        if args.baseline_bin and res["status"] != "skip":
            base_res = replay_transcript(
                transcript,
                args.baseline_bin,
                env=env,
                cwd=REPO_ROOT,
                timeout=args.timeout,
                notify_timeout=args.notify_timeout,
                include_disabled=args.include_disabled,
                strict_exit=False,
            )
            b_diffs = diff_sessions(
                res.get("received") or [],
                base_res.get("received") or [],
                ignore_keys=ignore_keys,
            )
            res["baseline_diffs"] = b_diffs
            if b_diffs:
                res["status"] = "fail"
                res["errors"].extend(f"[baseline-diff] {d}" for d in b_diffs)

        if args.record:
            recorded[path.name] = {
                "exit_code": res.get("exit_code"),
                "received": res.get("received", []),
            }

        # Strip bulky raw responses unless verbose/record was requested.
        report_entry = {k: v for k, v in res.items() if k != "received"}
        results.append(report_entry)

        tag = res["status"].upper()
        detail = ""
        if res["status"] == "skip":
            detail = f" ({res.get('reason', '')})"
        elif res["status"] == "fail":
            detail = f" ({res['errors'][0]})" if res["errors"] else ""
        elif args.verbose:
            detail = f" (sent={res['messages_sent']} recv={res['messages_received']})"
        print(f"  [{tag:4s}] {path.name}{detail}")

    wall_s = time.perf_counter() - t_start
    passed = sum(1 for r in results if r["status"] == "pass")
    failed = sum(1 for r in results if r["status"] == "fail")
    skipped = sum(1 for r in results if r["status"] == "skip")
    lat_stats = compute_latency_stats(results)

    print(
        f"\nSummary: total={len(results)} pass={passed} fail={failed} skip={skipped} "
        f"wall={wall_s:.2f}s"
    )
    if lat_stats:
        print("Latency (ms):")
        for method, s in lat_stats.items():
            print(
                f"  {method:34s} n={s['count']:3d} "
                f"p50={s['p50_ms']:7.3f} p95={s['p95_ms']:7.3f} "
                f"p99={s['p99_ms']:7.3f} max={s['max_ms']:7.3f}"
            )

    if args.record:
        rec_path = Path(args.record)
        rec_path.parent.mkdir(parents=True, exist_ok=True)
        with rec_path.open("w", encoding="utf-8") as fh:
            json.dump(recorded, fh, indent=2, sort_keys=True)
            fh.write("\n")

    if args.json_out:
        jout = Path(args.json_out)
        jout.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "bin": bin_path,
            "baseline_bin": args.baseline_bin,
            "total": len(results),
            "passed": passed,
            "failed": failed,
            "skipped": skipped,
            "wall_time_s": round(wall_s, 3),
            "latency_ms": lat_stats,
            "results": results,
        }
        with jout.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True)
            fh.write("\n")

    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
