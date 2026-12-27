#!/usr/bin/env python3
"""Opus §5 performance benchmark suite for `mo-lsp` v4 (`-O3` release binaries).

Measures all 8 §5 budgets with exact p50 / p95 / p99 / max latencies and peak RSS
(`os.wait4` `ru_maxrss` and `/proc/<pid>/status` `VmRSS` / `VmHWM`), emitting a
structured table and optional `--json-out` report.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import pathlib
import select
import subprocess
import sys
import tempfile
import time
from typing import Any


REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
DEFAULT_CHECK_BIN = REPO_ROOT / "bin" / "mo-check"
DEFAULT_LSP_BIN = REPO_ROOT / "bin" / "mo-lsp"
DEFAULT_MODULAR_DIR = pathlib.Path(
    os.environ.get("MO_V4_MODULAR_DIR", "/home/antigravity/deps/modular")
)


# ---------------------------------------------------------------------------
# Statistics & Process Utilities
# ---------------------------------------------------------------------------


def percentile(values: list[float], p: float) -> float:
    """Linear-interpolated percentile over non-empty values."""
    if not values:
        return 0.0
    s = sorted(values)
    if len(s) == 1:
        return s[0]
    k = (len(s) - 1) * (p / 100.0)
    lo = math.floor(k)
    hi = math.ceil(k)
    if lo == hi:
        return s[int(k)]
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def summarize_ms(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0, "min": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0, "mean": 0.0}
    return {
        "n": len(values),
        "min": round(min(values), 3),
        "p50": round(percentile(values, 50.0), 3),
        "p95": round(percentile(values, 95.0), 3),
        "p99": round(percentile(values, 99.0), 3),
        "max": round(max(values), 3),
        "mean": round(sum(values) / len(values), 3),
    }


def _ru_maxrss_mib(ru_maxrss: int) -> float:
    # Linux reports KiB; macOS reports bytes.
    if sys.platform == "darwin":
        return ru_maxrss / (1024.0 * 1024.0)
    return ru_maxrss / 1024.0


def run_with_wait4(
    cmd: list[str],
    cwd: pathlib.Path,
    timeout_s: float = 300.0,
    env: dict[str, str] | None = None,
) -> tuple[int, str, str, float, float]:
    """Run subprocess, returning (rc, stdout, stderr, wall_ms, peak_rss_mib)."""
    with (
        tempfile.TemporaryFile(mode="w+b") as out_f,
        tempfile.TemporaryFile(mode="w+b") as err_f,
    ):
        t0 = time.perf_counter_ns()
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            stdout=out_f,
            stderr=err_f,
            env=env,
        )
        timed_out = False
        ru_maxrss_kb = 0
        rc = -1
        deadline = time.monotonic() + timeout_s
        try:
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    timed_out = True
                    proc.kill()
                    _, status, rusage = os.wait4(proc.pid, 0)
                    ru_maxrss_kb = rusage.ru_maxrss
                    rc = os.waitstatus_to_exitcode(status)
                    break
                pid, status, rusage = os.wait4(proc.pid, os.WNOHANG)
                if pid != 0:
                    ru_maxrss_kb = rusage.ru_maxrss
                    rc = os.waitstatus_to_exitcode(status)
                    break
                time.sleep(min(0.002, remaining))
        finally:
            proc.returncode = rc
            t1 = time.perf_counter_ns()
        out_f.seek(0)
        err_f.seek(0)
        stdout = out_f.read().decode("utf-8", errors="replace")
        stderr = err_f.read().decode("utf-8", errors="replace")
        if timed_out:
            stderr = f"{stderr}\n[bench] timed out after {timeout_s}s".strip()
        wall_ms = (t1 - t0) / 1_000_000.0
        return rc, stdout, stderr, wall_ms, _ru_maxrss_mib(ru_maxrss_kb)


def read_proc_rss_mib(pid: int) -> tuple[float, float]:
    """Read (VmRSS_MiB, VmHWM_MiB) from /proc/<pid>/status."""
    vm_rss_kb = 0.0
    vm_hwm_kb = 0.0
    try:
        with open(f"/proc/{pid}/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    vm_rss_kb = float(line.split()[1])
                elif line.startswith("VmHWM:"):
                    vm_hwm_kb = float(line.split()[1])
    except OSError:
        pass
    return vm_rss_kb / 1024.0, vm_hwm_kb / 1024.0


def count_files_and_loc(root: pathlib.Path) -> tuple[int, int]:
    files = sorted(root.rglob("*.mojo"))
    loc = 0
    for fp in files:
        with fp.open("rb") as f:
            loc += f.read().count(b"\n")
    return len(files), loc


def count_json_diagnostics(stdout: str, stderr: str) -> tuple[int, int, int]:
    """Return (errors, warnings, parse_failures) from mo-check JSON output."""
    text = stdout.strip()
    if not text:
        return 0, 0, 0
    errors = 0
    warnings = 0
    try:
        obj = json.loads(text)
        if isinstance(obj, dict) and isinstance(obj.get("summary"), dict):
            summary = obj["summary"]
            return int(summary.get("errors", 0)), int(summary.get("warnings", 0)), 0
        items = obj if isinstance(obj, list) else obj.get("diagnostics", [])
        if isinstance(items, list):
            for it in items:
                sev = str(it.get("severity", "")).lower()
                if sev in ("error", "1", "fatal"):
                    errors += 1
                elif sev in ("warning", "warn", "2"):
                    warnings += 1
            return errors, warnings, 0
    except json.JSONDecodeError:
        pass
    bad = 0
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            it = json.loads(line)
        except json.JSONDecodeError:
            bad += 1
            continue
        if isinstance(it, dict):
            sev = str(it.get("severity", "")).lower()
            if sev in ("error", "1", "fatal"):
                errors += 1
            elif sev in ("warning", "warn", "2"):
                warnings += 1
    return errors, warnings, bad


def check_opt_level(bin_path: pathlib.Path) -> str:
    opt_file = bin_path.parent / f".{bin_path.name}.opt"
    if opt_file.is_file():
        return opt_file.read_text(encoding="utf-8", errors="replace").strip() or "unknown"
    return "unknown"


# ---------------------------------------------------------------------------
# Minimal Framed Stdio JSON-RPC Client for `bin/mo-lsp`
# ---------------------------------------------------------------------------


def utf16_len(s: str) -> int:
    return len(s.encode("utf-16-le")) // 2


def encode_frame(payload: dict[str, Any]) -> bytes:
    body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    return f"Content-Length: {len(body)}\r\n\r\n".encode("ascii") + body


class LspClient:
    """Synchronous/pipelined framed stdio JSON-RPC client with exact timestamps."""

    def __init__(self, lsp_bin: pathlib.Path, include_roots: list[pathlib.Path], cache_dir: pathlib.Path):
        cmd = [str(lsp_bin)]
        for r in include_roots:
            cmd.extend(["-I", str(r)])
        cmd.extend(["--cache-dir", str(cache_dir)])
        self.cmd = cmd
        self.proc = subprocess.Popen(
            cmd,
            cwd=str(REPO_ROOT),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        )
        assert self.proc.stdin is not None
        assert self.proc.stdout is not None
        assert self.proc.stderr is not None
        self._stdin_fd = self.proc.stdin.fileno()
        self._stdout_fd = self.proc.stdout.fileno()
        self._buf = bytearray()
        self._next_id = 1
        self.notifications: list[tuple[float, dict[str, Any]]] = []
        self.responses: dict[int, tuple[float, dict[str, Any]]] = {}

    @property
    def pid(self) -> int:
        return self.proc.pid

    def alloc_id(self) -> int:
        rid = self._next_id
        self._next_id += 1
        return rid

    def send_raw(self, payload: dict[str, Any]) -> float:
        frame = encode_frame(payload)
        t_ns = time.perf_counter_ns()
        view = memoryview(frame)
        sent = 0
        while sent < len(frame):
            n = os.write(self._stdin_fd, view[sent:])
            if n <= 0:
                raise RuntimeError("short write to LSP stdin")
            sent += n
        return t_ns / 1_000_000.0

    def send_notification(self, method: str, params: dict[str, Any]) -> float:
        return self.send_raw({"jsonrpc": "2.0", "method": method, "params": params})

    def send_request(self, method: str, params: dict[str, Any]) -> tuple[int, float]:
        rid = self.alloc_id()
        t_ms = self.send_raw({"jsonrpc": "2.0", "id": rid, "method": method, "params": params})
        return rid, t_ms

    def _try_pop_message(self) -> dict[str, Any] | None:
        sep = self._buf.find(b"\r\n\r\n")
        sep_len = 4
        if sep == -1:
            sep = self._buf.find(b"\n\n")
            sep_len = 2
        if sep == -1:
            return None
        header = bytes(self._buf[:sep]).decode("ascii", errors="replace")
        length = None
        for line in header.splitlines():
            if line.lower().startswith("content-length:"):
                length = int(line.split(":", 1)[1].strip())
                break
        if length is None:
            raise RuntimeError(f"missing Content-Length in header: {header!r}")
        total = sep + sep_len + length
        if len(self._buf) < total:
            return None
        raw = bytes(self._buf[sep + sep_len : total])
        del self._buf[:total]
        return json.loads(raw.decode("utf-8"))

    def read_one(self, timeout_s: float = 30.0) -> tuple[float, dict[str, Any]]:
        deadline = time.monotonic() + timeout_s
        while True:
            msg = self._try_pop_message()
            if msg is not None:
                t_ms = time.perf_counter_ns() / 1_000_000.0
                if "id" in msg and "method" not in msg:
                    self.responses[int(msg["id"])] = (t_ms, msg)
                else:
                    self.notifications.append((t_ms, msg))
                return t_ms, msg
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise TimeoutError(f"timed out waiting for LSP message after {timeout_s}s")
            rlist, _, _ = select.select([self._stdout_fd], [], [], rem)
            if not rlist:
                raise TimeoutError(f"timed out waiting for LSP message after {timeout_s}s")
            chunk = os.read(self._stdout_fd, 65536)
            if not chunk:
                err_tail = ""
                try:
                    err_tail = self.proc.stderr.read().decode("utf-8", errors="replace")[-500:]
                except Exception:
                    pass
                raise RuntimeError(f"unexpected EOF from mo-lsp (stderr={err_tail!r})")
            self._buf.extend(chunk)

    def wait_response(self, rid: int, timeout_s: float = 30.0) -> tuple[float, dict[str, Any]]:
        if rid in self.responses:
            return self.responses.pop(rid)
        deadline = time.monotonic() + timeout_s
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise TimeoutError(f"timed out waiting for response id={rid}")
            self.read_one(timeout_s=rem)
            if rid in self.responses:
                return self.responses.pop(rid)

    def wait_publish(self, uri: str, min_version: int | None = None, timeout_s: float = 30.0) -> tuple[float, dict[str, Any]]:
        deadline = time.monotonic() + timeout_s
        while True:
            for idx, (t_ms, msg) in enumerate(self.notifications):
                if msg.get("method") == "textDocument/publishDiagnostics":
                    params = msg.get("params", {})
                    if params.get("uri") == uri:
                        ver = params.get("version")
                        if min_version is None or (ver is not None and ver >= min_version):
                            self.notifications.pop(idx)
                            return t_ms, msg
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise TimeoutError(f"timed out waiting for publishDiagnostics uri={uri} ver>={min_version}")
            self.read_one(timeout_s=rem)

    def initialize(self, root_uri: str | None = None) -> float:
        params: dict[str, Any] = {
            "processId": os.getpid(),
            "rootUri": root_uri or REPO_ROOT.as_uri(),
            "capabilities": {},
        }
        rid, t0 = self.send_request("initialize", params)
        t1, resp = self.wait_response(rid)
        if "error" in resp:
            raise RuntimeError(f"initialize failed: {resp['error']}")
        self.send_notification("initialized", {})
        return t1 - t0

    def shutdown_and_close(self) -> tuple[int, float]:
        try:
            rid, _ = self.send_request("shutdown", {})
            self.wait_response(rid, timeout_s=10.0)
            self.send_notification("exit", {})
        except Exception:
            try:
                self.proc.kill()
            except OSError:
                pass
        _, status, rusage = os.wait4(self.proc.pid, 0)
        rc = os.waitstatus_to_exitcode(status)
        self.proc.returncode = rc
        for f in (self.proc.stdin, self.proc.stdout, self.proc.stderr):
            if f is not None:
                try:
                    f.close()
                except OSError:
                    pass
        return rc, _ru_maxrss_mib(rusage.ru_maxrss)


# ---------------------------------------------------------------------------
# In-memory Edit Helper (never mutates files on disk)
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class DocTracker:
    path: pathlib.Path
    uri: str
    lines: list[str]  # exact lines including trailing '\n'
    version: int = 1

    @classmethod
    def from_file(cls, path: pathlib.Path) -> "DocTracker":
        text = path.read_text(encoding="utf-8")
        return cls(path=path, uri=path.as_uri(), lines=text.splitlines(keepends=True), version=1)

    @property
    def text(self) -> str:
        return "".join(self.lines)

    def make_line_replace_change(self, line_idx: int, new_line: str) -> dict[str, Any]:
        """Return an incremental LSP contentChange replacing line_idx (keeping trailing newline)."""
        old_line = self.lines[line_idx]
        old_body = old_line[:-1] if old_line.endswith("\n") else old_line
        new_full = new_line if new_line.endswith("\n") else (new_line + "\n")
        change = {
            "range": {
                "start": {"line": line_idx, "character": 0},
                "end": {"line": line_idx, "character": utf16_len(old_body)},
            },
            "text": new_full[:-1] if old_line.endswith("\n") else new_line,
        }
        self.lines[line_idx] = new_full if old_line.endswith("\n") else new_line
        self.version += 1
        return change

    def make_insert_line_change(self, line_idx: int, line_text: str) -> dict[str, Any]:
        full = line_text if line_text.endswith("\n") else (line_text + "\n")
        change = {
            "range": {
                "start": {"line": line_idx, "character": 0},
                "end": {"line": line_idx, "character": 0},
            },
            "text": full,
        }
        self.lines.insert(line_idx, full)
        self.version += 1
        return change

    def make_delete_line_change(self, line_idx: int) -> dict[str, Any]:
        change = {
            "range": {
                "start": {"line": line_idx, "character": 0},
                "end": {"line": line_idx + 1, "character": 0},
            },
            "text": "",
        }
        del self.lines[line_idx]
        self.version += 1
        return change


def drain_publish_for_version(
    client: LspClient,
    uri: str,
    version: int,
) -> tuple[float | None, int | None]:
    """Return (t_ms, diag_count) if publishDiagnostics for version already arrived."""
    for idx, (t_ms, msg) in enumerate(client.notifications):
        if msg.get("method") == "textDocument/publishDiagnostics":
            p = msg.get("params", {})
            if p.get("uri") == uri and p.get("version") == version:
                client.notifications.pop(idx)
                return t_ms, len(p.get("diagnostics", []))
    return None, None


def find_line_containing(lines: list[str], needle: str, start: int = 0) -> int:
    for i in range(start, len(lines)):
        if needle in lines[i]:
            return i
    raise ValueError(f"could not find {needle!r} starting at line {start}")


# ---------------------------------------------------------------------------
# Benchmarks 1..8
# ---------------------------------------------------------------------------


def bench_1_cold_start(
    check_bin: pathlib.Path,
    cache_dir: pathlib.Path,
    runs: int,
) -> dict[str, Any]:
    """1. Cold start to first diagnostic (hello world, warm .moimg mmap cache)."""
    with tempfile.TemporaryDirectory(prefix="mo_v4_bench_hello_") as td:
        td_path = pathlib.Path(td)
        hello_ok = td_path / "hello.mojo"
        hello_ok.write_text('def main():\n    print("hello, world")\n', encoding="utf-8")
        hello_err = td_path / "hello_diag.mojo"
        hello_err.write_text('def main():\n    var x: Int = "hi"\n    _ = x\n', encoding="utf-8")

        # Warm .moimg cache and OS page cache.
        for _ in range(2):
            run_with_wait4(
                [str(check_bin), "--cache-dir", str(cache_dir), str(hello_ok)],
                cwd=REPO_ROOT,
            )

        ok_times: list[float] = []
        ok_rss: list[float] = []
        ok_rcs: list[int] = []
        for _ in range(runs):
            rc, _, _, wall_ms, rss_mib = run_with_wait4(
                [str(check_bin), "--cache-dir", str(cache_dir), str(hello_ok)],
                cwd=REPO_ROOT,
            )
            ok_times.append(wall_ms)
            ok_rss.append(rss_mib)
            ok_rcs.append(rc)

        diag_times: list[float] = []
        diag_rss: list[float] = []
        diag_nonempty = 0
        for _ in range(runs):
            rc, stdout, stderr, wall_ms, rss_mib = run_with_wait4(
                [str(check_bin), "--cache-dir", str(cache_dir), "--output-format", "json", str(hello_err)],
                cwd=REPO_ROOT,
            )
            diag_times.append(wall_ms)
            diag_rss.append(rss_mib)
            errs, warns, _ = count_json_diagnostics(stdout, stderr)
            if errs + warns > 0:
                diag_nonempty += 1

    ok_stats = summarize_ms(ok_times)
    diag_stats = summarize_ms(diag_times)
    budget_ms = 50.0
    passed = ok_stats["p50"] <= budget_ms and all(rc == 0 for rc in ok_rcs)
    return {
        "id": 1,
        "name": "Cold start to first diagnostic (hello world)",
        "target": "<= 50 ms",
        "budget_ms": budget_ms,
        "hello_ok": {
            "latency_ms": ok_stats,
            "peak_rss_mib": summarize_ms(ok_rss),
            "exit_codes": sorted(set(ok_rcs)),
        },
        "hello_first_diag": {
            "latency_ms": diag_stats,
            "peak_rss_mib": summarize_ms(diag_rss),
            "runs_with_diag": diag_nonempty,
        },
        "status": "PASS" if passed else "MISS",
        "note": "median (p50) on hello.mojo with warm .moimg cache; hello_diag.mojo also timed separately",
    }


def bench_2_open_10k(
    lsp_bin: pathlib.Path,
    cache_dir: pathlib.Path,
    target_file: pathlib.Path,
    runs: int,
) -> dict[str, Any]:
    """2. Open 10K+-line file (check_body.mojo, ~34.4K lines)."""
    text = target_file.read_text(encoding="utf-8")
    uri = target_file.as_uri()
    line_count = len(text.splitlines())

    init_ms: list[float] = []
    visible_first_pub_ms: list[float] = []
    full_diag_ms: list[float] = []
    diag_pull_first_ms: list[float] = []
    diag_pull_unchanged_ms: list[float] = []
    sem_range_ms: list[float] = []
    sem_full_ms: list[float] = []
    rss_vals: list[float] = []
    visible_diag_counts: list[int] = []
    diag_counts: list[int] = []
    pub_counts: list[int] = []

    for _ in range(runs):
        client = LspClient(lsp_bin, [REPO_ROOT / "src", REPO_ROOT / "third_party/perno"], cache_dir)
        try:
            init_ms.append(client.initialize())
            t0 = client.send_notification(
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
            # Phase A: first publishDiagnostics (visible-range-first on large files).
            t_pub, pub_msg = client.wait_publish(uri, min_version=1, timeout_s=60.0)
            visible_first_pub_ms.append(t_pub - t0)
            visible_diag_counts.append(len(pub_msg.get("params", {}).get("diagnostics", [])))
            pubs_seen = 1

            # Phase B barrier: wait for full-file diagnostics completion before issuing
            # extra requests so did_open_full_diag_ms reflects pure open->full latency.
            rid, t_dp = client.send_request(
                "textDocument/diagnostic",
                {"textDocument": {"uri": uri}},
            )
            t_dp_done, dp_resp = client.wait_response(rid, timeout_s=60.0)
            full_diag_ms.append(t_dp_done - t0)
            diag_pull_first_ms.append(t_dp_done - t_dp)
            dp_res = dp_resp.get("result", {})
            diag_counts.append(len(dp_res.get("items", [])))
            prev_rid = dp_res.get("resultId")

            # Drain any Phase-B publishDiagnostics already delivered before the barrier returned.
            while True:
                t_extra, _ = drain_publish_for_version(client, uri, 1)
                if t_extra is None:
                    break
                pubs_seen += 1
            pub_counts.append(pubs_seen)

            # Visible-range semantic tokens (first 80 lines).
            rid, t_sr = client.send_request(
                "textDocument/semanticTokens/range",
                {
                    "textDocument": {"uri": uri},
                    "range": {
                        "start": {"line": 0, "character": 0},
                        "end": {"line": 80, "character": 0},
                    },
                },
            )
            t_sr_done, _ = client.wait_response(rid, timeout_s=30.0)
            sem_range_ms.append(t_sr_done - t_sr)

            # Pull diagnostic (unchanged).
            rid, t_du = client.send_request(
                "textDocument/diagnostic",
                {"textDocument": {"uri": uri}, "previousResultId": prev_rid},
            )
            t_du_done, _ = client.wait_response(rid, timeout_s=30.0)
            diag_pull_unchanged_ms.append(t_du_done - t_du)

            # Full semantic tokens.
            rid, t_sf = client.send_request(
                "textDocument/semanticTokens/full",
                {"textDocument": {"uri": uri}},
            )
            t_sf_done, _ = client.wait_response(rid, timeout_s=30.0)
            sem_full_ms.append(t_sf_done - t_sf)

            vm_rss, _ = read_proc_rss_mib(client.pid)
            rss_vals.append(vm_rss)
        finally:
            _, max_rss = client.shutdown_and_close()
            if rss_vals:
                rss_vals[-1] = max(rss_vals[-1], max_rss)

    vis_stats = summarize_ms(visible_first_pub_ms)
    full_stats = summarize_ms(full_diag_ms)
    sr_stats = summarize_ms(sem_range_ms)
    dp_stats = summarize_ms(diag_pull_first_ms)
    full_pass = full_stats["p50"] <= 300.0
    vis_diag_pass = vis_stats["p50"] <= 100.0
    return {
        "id": 2,
        "name": f"Open 10K-line file ({target_file.relative_to(REPO_ROOT)}, {line_count} LOC)",
        "target": "full <= 300 ms, visible-range <= 100 ms",
        "lines": line_count,
        "init_ms": summarize_ms(init_ms),
        "visible_first_pub_ms": vis_stats,
        "did_open_full_diag_ms": full_stats,
        "semantic_tokens_range_ms": sr_stats,
        "semantic_tokens_full_ms": summarize_ms(sem_full_ms),
        "pull_diag_first_ms": dp_stats,
        "pull_diag_unchanged_ms": summarize_ms(diag_pull_unchanged_ms),
        "visible_diag_counts": visible_diag_counts,
        "diag_counts": diag_counts,
        "publish_counts": pub_counts,
        "peak_rss_mib": summarize_ms(rss_vals),
        "full_status": "PASS" if full_pass else "MISS",
        "visible_status": "PASS" if vis_diag_pass else "MISS",
        "status": "PASS" if (full_pass and vis_diag_pass) else "MISS",
        "note": (
            "visible_first_pub_ms times didOpen -> first publishDiagnostics (Phase A, <= 100 ms); "
            "did_open_full_diag_ms times didOpen -> full Phase-B completion via textDocument/diagnostic barrier (<= 300 ms)"
        ),
    }


def _open_and_sync_doc(client: LspClient, doc: DocTracker) -> str | None:
    client.send_notification(
        "textDocument/didOpen",
        {
            "textDocument": {
                "uri": doc.uri,
                "languageId": "mojo",
                "version": doc.version,
                "text": doc.text,
            }
        },
    )
    client.wait_publish(doc.uri, min_version=doc.version, timeout_s=60.0)
    rid, _ = client.send_request("textDocument/diagnostic", {"textDocument": {"uri": doc.uri}})
    _, resp = client.wait_response(rid, timeout_s=30.0)
    return resp.get("result", {}).get("resultId")


def bench_3_body_keystroke(
    lsp_bin: pathlib.Path,
    cache_dir: pathlib.Path,
    target_file: pathlib.Path,
    edits: int,
) -> dict[str, Any]:
    """3. Keystroke in a function body -> diagnostics (check_body.mojo)."""
    doc = DocTracker.from_file(target_file)
    # Place marker inside `_check_attr_on_type` (right before its error-base guard).
    body_idx = find_line_containing(doc.lines, "def _check_attr_on_type(")
    insert_idx = find_line_containing(doc.lines, "if base.is_error or base.type_id == ERROR_TYPE_ID:", start=body_idx)
    line_text = doc.lines[insert_idx]
    indent = line_text[: len(line_text) - len(line_text.lstrip(" "))]

    client = LspClient(lsp_bin, [REPO_ROOT / "src", REPO_ROOT / "third_party/perno"], cache_dir)
    all_ms: list[float] = []
    ws_ms: list[float] = []
    stmt_ms: list[float] = []
    barrier_rtt_ms: list[float] = []
    published_count = 0
    rss_peak = 0.0
    try:
        client.initialize()
        prev_rid = _open_and_sync_doc(client, doc)

        # Measure baseline unchanged pull-diagnostic RTT overhead.
        for _ in range(5):
            rid, t0 = client.send_request(
                "textDocument/diagnostic",
                {"textDocument": {"uri": doc.uri}, "previousResultId": prev_rid},
            )
            t1, resp = client.wait_response(rid, timeout_s=30.0)
            barrier_rtt_ms.append(t1 - t0)
            prev_rid = resp.get("result", {}).get("resultId", prev_rid)

        # Insert a dedicated editable line inside `_check_attr_on_type` and warm up 2 edits.
        c0 = doc.make_insert_line_change(insert_idx, f"{indent}# bench marker")
        client.send_notification(
            "textDocument/didChange",
            {"textDocument": {"uri": doc.uri, "version": doc.version}, "contentChanges": [c0]},
        )
        rid, _ = client.send_request(
            "textDocument/diagnostic",
            {"textDocument": {"uri": doc.uri}, "previousResultId": prev_rid},
        )
        _, resp = client.wait_response(rid, timeout_s=30.0)
        prev_rid = resp.get("result", {}).get("resultId", prev_rid)
        drain_publish_for_version(client, doc.uri, doc.version)

        for i in range(edits):
            is_ws = (i % 2 == 0)
            if is_ws:
                new_line = f"{indent}{' ' * ((i % 4) + 1)}"
            else:
                new_line = f"{indent}var _bench_v = {i}; _ = _bench_v"
            change = doc.make_line_replace_change(insert_idx, new_line)
            ver = doc.version
            t0 = client.send_notification(
                "textDocument/didChange",
                {"textDocument": {"uri": doc.uri, "version": ver}, "contentChanges": [change]},
            )
            # Server suppresses duplicate publishDiagnostics when digest is unchanged,
            # so pipeline a pull-diagnostic barrier to measure true completion time.
            rid, _ = client.send_request(
                "textDocument/diagnostic",
                {"textDocument": {"uri": doc.uri}, "previousResultId": prev_rid},
            )
            t1, resp = client.wait_response(rid, timeout_s=30.0)
            prev_rid = resp.get("result", {}).get("resultId", prev_rid)
            t_pub, _ = drain_publish_for_version(client, doc.uri, ver)
            if t_pub is not None:
                published_count += 1
            dt = t1 - t0
            all_ms.append(dt)
            if is_ws:
                ws_ms.append(dt)
            else:
                stmt_ms.append(dt)

        _, rss_peak = read_proc_rss_mib(client.pid)
    finally:
        _, max_rss = client.shutdown_and_close()
        rss_peak = max(rss_peak, max_rss)

    stats = summarize_ms(all_ms)
    passed = stats["p50"] <= 15.0 and stats["p99"] <= 50.0
    return {
        "id": 3,
        "name": f"Body keystroke -> diagnostics ({target_file.name})",
        "target": "p50 <= 15 ms, p99 <= 50 ms",
        "edits": edits,
        "all_ms": stats,
        "whitespace_ms": summarize_ms(ws_ms),
        "statement_ms": summarize_ms(stmt_ms),
        "barrier_rtt_baseline_ms": summarize_ms(barrier_rtt_ms),
        "publish_notifications_received": published_count,
        "peak_rss_mib": round(rss_peak, 2),
        "status": "PASS" if passed else "MISS",
        "note": (
            "incremental ranged didChange inside _check_attr_on_type; timed to completion "
            "via pipelined textDocument/diagnostic barrier (since identical digest suppresses publishDiagnostics)"
        ),
    }


def bench_4_transient_syntax_error(
    lsp_bin: pathlib.Path,
    cache_dir: pathlib.Path,
    target_file: pathlib.Path,
    cycles: int,
) -> dict[str, Any]:
    """4. Transient syntax-error keystroke inside one function body."""
    doc = DocTracker.from_file(target_file)
    body_idx = find_line_containing(doc.lines, "def _check_attr_on_type(")
    insert_idx = find_line_containing(doc.lines, "if base.is_error or base.type_id == ERROR_TYPE_ID:", start=body_idx)
    line_text = doc.lines[insert_idx]
    indent = line_text[: len(line_text) - len(line_text.lstrip(" "))]

    client = LspClient(lsp_bin, [REPO_ROOT / "src", REPO_ROOT / "third_party/perno"], cache_dir)
    intro_ms: list[float] = []
    fix_ms: list[float] = []
    all_ms: list[float] = []
    published_count = 0
    error_counts: list[int] = []
    try:
        client.initialize()
        prev_rid = _open_and_sync_doc(client, doc)
        c0 = doc.make_insert_line_change(insert_idx, f"{indent}# syntax bench")
        client.send_notification(
            "textDocument/didChange",
            {"textDocument": {"uri": doc.uri, "version": doc.version}, "contentChanges": [c0]},
        )
        rid, _ = client.send_request(
            "textDocument/diagnostic",
            {"textDocument": {"uri": doc.uri}, "previousResultId": prev_rid},
        )
        _, resp = client.wait_response(rid, timeout_s=30.0)
        prev_rid = resp.get("result", {}).get("resultId", prev_rid)
        drain_publish_for_version(client, doc.uri, doc.version)

        for i in range(cycles):
            # Introduce syntax error (header hash unchanged).
            c_err = doc.make_line_replace_change(insert_idx, f"{indent}var _broken_{i} = (")
            ver_err = doc.version
            t0 = client.send_notification(
                "textDocument/didChange",
                {"textDocument": {"uri": doc.uri, "version": ver_err}, "contentChanges": [c_err]},
            )
            rid, _ = client.send_request(
                "textDocument/diagnostic",
                {"textDocument": {"uri": doc.uri}, "previousResultId": prev_rid},
            )
            t1, resp = client.wait_response(rid, timeout_s=30.0)
            prev_rid = resp.get("result", {}).get("resultId", prev_rid)
            t_pub, dcnt = drain_publish_for_version(client, doc.uri, ver_err)
            if t_pub is not None:
                published_count += 1
                if dcnt is not None:
                    error_counts.append(dcnt)
            dt_err = (t_pub - t0) if t_pub is not None else (t1 - t0)
            intro_ms.append(dt_err)
            all_ms.append(dt_err)

            # Fix syntax error.
            c_fix = doc.make_line_replace_change(insert_idx, f"{indent}# syntax bench clean {i}")
            ver_fix = doc.version
            t0 = client.send_notification(
                "textDocument/didChange",
                {"textDocument": {"uri": doc.uri, "version": ver_fix}, "contentChanges": [c_fix]},
            )
            rid, _ = client.send_request(
                "textDocument/diagnostic",
                {"textDocument": {"uri": doc.uri}, "previousResultId": prev_rid},
            )
            t1, resp = client.wait_response(rid, timeout_s=30.0)
            prev_rid = resp.get("result", {}).get("resultId", prev_rid)
            t_pub, _ = drain_publish_for_version(client, doc.uri, ver_fix)
            if t_pub is not None:
                published_count += 1
            dt_fix = (t_pub - t0) if t_pub is not None else (t1 - t0)
            fix_ms.append(dt_fix)
            all_ms.append(dt_fix)
    finally:
        client.shutdown_and_close()

    stats = summarize_ms(all_ms)
    passed = stats["p50"] <= 15.0 and stats["p99"] <= 50.0
    return {
        "id": 4,
        "name": f"Transient syntax-error keystroke ({target_file.name})",
        "target": "within body-edit budget (p50 <= 15 ms, p99 <= 50 ms)",
        "total_edits": cycles * 2,
        "all_ms": stats,
        "introduce_err_ms": summarize_ms(intro_ms),
        "fix_err_ms": summarize_ms(fix_ms),
        "publish_notifications_received": published_count,
        "diag_count_on_error_sample": error_counts[:5],
        "status": "PASS" if passed else "MISS",
    }


def bench_5_interactive_under_load(
    lsp_bin: pathlib.Path,
    cache_dir: pathlib.Path,
    target_file: pathlib.Path,
    cycles: int,
) -> dict[str, Any]:
    """5. Completion / hover / signatureHelp under concurrent background load."""
    doc = DocTracker.from_file(target_file)
    body_idx = find_line_containing(doc.lines, "def _check_attr_on_type(")
    insert_idx = find_line_containing(doc.lines, "if base.is_error or base.type_id == ERROR_TYPE_ID:", start=body_idx)
    line_text = doc.lines[insert_idx]
    indent = line_text[: len(line_text) - len(line_text.lstrip(" "))]

    # Positions inside `_check_attr_on_type` (shifted by +1 once marker line is inserted).
    cursor_line = find_line_containing(doc.lines, "rv = self.body.ir.get_op_result(op_id, 0)")
    cursor_txt = doc.lines[cursor_line]
    comp_col = cursor_txt.index("self.body.ir.") + len("self.body.ir.")
    hover_col = cursor_txt.index("self.") + 2
    sig_col = cursor_txt.index("get_op_result(") + len("get_op_result(")

    # Shifted line index after inserting 1 line above `cursor_line` if `insert_idx <= cursor_line`.
    def adj(orig_line: int) -> int:
        return orig_line + (1 if insert_idx <= orig_line else 0)

    client = LspClient(lsp_bin, [REPO_ROOT / "src", REPO_ROOT / "third_party/perno"], cache_dir)
    idle_comp: list[float] = []
    idle_hover: list[float] = []
    idle_sig: list[float] = []

    load_comp: list[float] = []
    load_hover: list[float] = []
    load_sig: list[float] = []
    load_all: list[float] = []
    pub_ms: list[float] = []
    errors = 0

    try:
        client.initialize()
        _open_and_sync_doc(client, doc)
        c0 = doc.make_insert_line_change(insert_idx, f"{indent}# load marker")
        client.send_notification(
            "textDocument/didChange",
            {"textDocument": {"uri": doc.uri, "version": doc.version}, "contentChanges": [c0]},
        )
        # Sync once before idle baseline.
        rid, _ = client.send_request("textDocument/diagnostic", {"textDocument": {"uri": doc.uri}})
        client.wait_response(rid, timeout_s=30.0)
        client.notifications.clear()

        pos_comp = {"line": adj(cursor_line), "character": comp_col}
        pos_hover = {"line": adj(cursor_line), "character": hover_col}
        pos_sig = {"line": adj(cursor_line), "character": sig_col}

        # Idle baseline (5 each).
        for _ in range(5):
            rid, t0 = client.send_request(
                "textDocument/completion",
                {"textDocument": {"uri": doc.uri}, "position": pos_comp},
            )
            t1, _ = client.wait_response(rid, timeout_s=30.0)
            idle_comp.append(t1 - t0)

            rid, t0 = client.send_request(
                "textDocument/hover",
                {"textDocument": {"uri": doc.uri}, "position": pos_hover},
            )
            t1, _ = client.wait_response(rid, timeout_s=30.0)
            idle_hover.append(t1 - t0)

            rid, t0 = client.send_request(
                "textDocument/signatureHelp",
                {"textDocument": {"uri": doc.uri}, "position": pos_sig},
            )
            t1, _ = client.wait_response(rid, timeout_s=30.0)
            idle_sig.append(t1 - t0)

        # Concurrent/pipelined load: send didChange immediately followed by
        # interleaved completion, hover, and signatureHelp without waiting.
        for i in range(cycles):
            # Alternate introducing/clearing a comment vs stmt so diagnostics fire too.
            new_line = (
                f"{indent}var _load_x = {i}; _ = _load_x"
                if (i % 2 == 0)
                else f"{indent}# load iter {i}"
            )
            change = doc.make_line_replace_change(insert_idx, new_line)
            t_chg = client.send_notification(
                "textDocument/didChange",
                {"textDocument": {"uri": doc.uri, "version": doc.version}, "contentChanges": [change]},
            )
            ver = doc.version

            # Interleave all 3 interactive requests immediately after didChange.
            order = [
                ("completion", "textDocument/completion", pos_comp),
                ("hover", "textDocument/hover", pos_hover),
                ("signatureHelp", "textDocument/signatureHelp", pos_sig),
            ]
            rot = i % 3
            rotated = order[rot:] + order[:rot]
            pending: dict[int, tuple[str, float]] = {}
            for kind, method, pos in rotated:
                rid, t_req = client.send_request(
                    method,
                    {"textDocument": {"uri": doc.uri}, "position": pos},
                )
                pending[rid] = (kind, t_req)

            while pending:
                t_msg, msg = client.read_one(timeout_s=30.0)
                if "id" in msg and "method" not in msg:
                    rid = int(msg["id"])
                    if rid in pending:
                        kind, t_req = pending.pop(rid)
                        dt = t_msg - t_req
                        if "error" in msg:
                            errors += 1
                        load_all.append(dt)
                        if kind == "completion":
                            load_comp.append(dt)
                        elif kind == "hover":
                            load_hover.append(dt)
                        else:
                            load_sig.append(dt)
                elif msg.get("method") == "textDocument/publishDiagnostics":
                    p = msg.get("params", {})
                    if p.get("uri") == doc.uri and p.get("version") == ver:
                        pub_ms.append(t_msg - t_chg)
            client.notifications.clear()
    finally:
        client.shutdown_and_close()

    all_stats = summarize_ms(load_all)
    comp_stats = summarize_ms(load_comp)
    hover_stats = summarize_ms(load_hover)
    sig_stats = summarize_ms(load_sig)
    passed = all_stats["p99"] <= 10.0 and errors == 0
    return {
        "id": 5,
        "name": "Completion / hover / signatureHelp under load",
        "target": "p99 <= 10 ms",
        "cycles": cycles,
        "errors": errors,
        "under_load_all_ms": all_stats,
        "under_load_completion_ms": comp_stats,
        "under_load_hover_ms": hover_stats,
        "under_load_signature_help_ms": sig_stats,
        "idle_completion_ms": summarize_ms(idle_comp),
        "idle_hover_ms": summarize_ms(idle_hover),
        "idle_signature_help_ms": summarize_ms(idle_sig),
        "publish_diag_during_load_ms": summarize_ms(pub_ms),
        "status": "PASS" if passed else "MISS",
        "note": (
            "didChange sent immediately before interleaved completion/hover/signatureHelp; "
            "each request latency measured from send to its JSON-RPC response independently of publishDiagnostics"
        ),
    }


def bench_6_batch_throughput(
    check_bin: pathlib.Path,
    cache_dir: pathlib.Path,
    target_dir: pathlib.Path,
    reps: int,
) -> dict[str, Any]:
    """6. Batch throughput on src/mo_v4 across -j 1, -j 4, and default (nproc)."""
    files, loc = count_files_and_loc(target_dir)
    nproc = os.cpu_count() or 1
    configs: list[tuple[str, list[str], int]] = [
        ("1", ["-j", "1"], 1),
        ("4", ["-j", "4"], 4),
        (f"default ({nproc})", [], nproc),
    ]
    results: dict[str, Any] = {}
    for label, jflags, cores in configs:
        times_s: list[float] = []
        rss_vals: list[float] = []
        err_cnt = 0
        warn_cnt = 0
        rc_last = 0
        for _ in range(reps):
            cmd = [
                str(check_bin),
                "--cache-dir",
                str(cache_dir),
                "-I",
                str(REPO_ROOT / "src"),
                "-I",
                str(REPO_ROOT / "third_party/perno"),
                "--output-format",
                "json",
                *jflags,
                str(target_dir),
            ]
            rc, stdout, stderr, wall_ms, rss_mib = run_with_wait4(cmd, cwd=REPO_ROOT, timeout_s=300.0)
            rc_last = rc
            times_s.append(wall_ms / 1000.0)
            rss_vals.append(rss_mib)
            err_cnt, warn_cnt, _ = count_json_diagnostics(stdout, stderr)
        med_s = percentile(times_s, 50.0)
        loc_per_s = (loc / med_s) if med_s > 0 else 0.0
        loc_per_s_core = loc_per_s / cores
        scaled_10c_s = (loc / (loc_per_s_core * 10.0)) if loc_per_s_core > 0 else 0.0
        results[label] = {
            "cores": cores,
            "runs_s": [round(t, 4) for t in times_s],
            "median_s": round(med_s, 4),
            "min_s": round(min(times_s), 4),
            "max_s": round(max(times_s), 4),
            "loc_per_s": round(loc_per_s, 1),
            "loc_per_s_per_core": round(loc_per_s_core, 1),
            "scaled_10c_s": round(scaled_10c_s, 3),
            "peak_rss_mib": round(max(rss_vals), 2),
            "errors": err_cnt,
            "warnings": warn_cnt,
            "exit_code": rc_last,
        }

    single_lps = results["1"]["loc_per_s"]
    def_key = f"default ({nproc})"
    def_lps_core = results[def_key]["loc_per_s_per_core"]
    single_lps_core = results["1"]["loc_per_s_per_core"]
    scaling_4c = round(results["4"]["loc_per_s"] / single_lps, 2) if single_lps > 0 else 0.0
    # §5 target is >= 40K LOC/s/core (<= 10s scaled to 10 cores).
    passed = single_lps_core >= 40_000.0 and def_lps_core >= 40_000.0 and results[def_key]["errors"] == 0
    return {
        "id": 6,
        "name": f"Batch throughput ({target_dir.relative_to(REPO_ROOT)}, {files} files, {loc:,} LOC)",
        "target": ">= 40K LOC/s/core (<= 10s scaled to 10 cores)",
        "files": files,
        "loc": loc,
        "nproc": nproc,
        "reps": reps,
        "configs": results,
        "scaling_4c_over_1c": scaling_4c,
        "status": "PASS" if passed else "MISS",
        "note": f"evaluated against both -j 1 ({single_lps_core:,.0f} LOC/s/core) and default nproc={nproc} ({def_lps_core:,.0f} LOC/s/core)",
    }


def bench_7_memory_long_session(
    lsp_bin: pathlib.Path,
    cache_dir: pathlib.Path,
    total_edits: int,
    sample_every: int,
) -> dict[str, Any]:
    """7. Memory over a long replayed edit session (>= 200 sequential didChange edits)."""
    paths = [
        REPO_ROOT / "src/mo_v4/mojoc_base/lower.mojo",
        REPO_ROOT / "src/mo_v4/sema_expr/check_body.mojo",
        REPO_ROOT / "src/mo_v4/lsp/server.mojo",
    ]
    markers = [
        ("def _type_bit_width(", "return 64"),
        ("def _is_aug_assign(", "return ("),
        ("def _handle_cancel(", "var cid ="),
    ]
    docs: list[DocTracker] = []
    insert_positions: list[tuple[int, str]] = []
    for p, (fn_sig, inner_needle) in zip(paths, markers):
        dt = DocTracker.from_file(p)
        fn_line = find_line_containing(dt.lines, fn_sig)
        ins_line = find_line_containing(dt.lines, inner_needle, start=fn_line)
        txt = dt.lines[ins_line]
        indent = txt[: len(txt) - len(txt.lstrip(" "))]
        docs.append(dt)
        insert_positions.append((ins_line, indent))

    client = LspClient(lsp_bin, [REPO_ROOT / "src", REPO_ROOT / "third_party/perno"], cache_dir)
    samples: list[dict[str, Any]] = []
    try:
        client.initialize()
        prev_rids: list[str | None] = []
        for idx, doc in enumerate(docs):
            prev_rids.append(_open_and_sync_doc(client, doc))
            ins_line, indent = insert_positions[idx]
            c0 = doc.make_insert_line_change(ins_line, f"{indent}# mem bench init")
            client.send_notification(
                "textDocument/didChange",
                {"textDocument": {"uri": doc.uri, "version": doc.version}, "contentChanges": [c0]},
            )
            rid, _ = client.send_request(
                "textDocument/diagnostic",
                {"textDocument": {"uri": doc.uri}, "previousResultId": prev_rids[idx]},
            )
            _, resp = client.wait_response(rid, timeout_s=30.0)
            prev_rids[idx] = resp.get("result", {}).get("resultId", prev_rids[idx])
        client.notifications.clear()

        rss0, hwm0 = read_proc_rss_mib(client.pid)
        samples.append({"edit": 0, "vm_rss_mib": round(rss0, 2), "vm_hwm_mib": round(hwm0, 2)})
        print(f"    [mem] edit=0 VmRSS={rss0:.2f}MiB VmHWM={hwm0:.2f}MiB", flush=True)

        t_start = time.perf_counter_ns()
        for step in range(1, total_edits + 1):
            idx = (step - 1) % len(docs)
            doc = docs[idx]
            ins_line, indent = insert_positions[idx]
            # Alternate comments, valid vars, and occasional transient edits (kept clean on end).
            mod = step % 4
            if mod == 0:
                new_line = f"{indent}# mem step {step}"
            elif mod == 1:
                new_line = f"{indent}var _mem_{step} = {step}; _ = _mem_{step}"
            elif mod == 2:
                new_line = f"{indent}# mem ws {step}   "
            else:
                new_line = f"{indent}var _mem_b = {step}; _ = _mem_b"
            chg = doc.make_line_replace_change(ins_line, new_line)
            client.send_notification(
                "textDocument/didChange",
                {"textDocument": {"uri": doc.uri, "version": doc.version}, "contentChanges": [chg]},
            )
            # Sync per edit to avoid stdout pipe deadlock when publishDiagnostics payloads grow.
            rid, _ = client.send_request(
                "textDocument/diagnostic",
                {"textDocument": {"uri": doc.uri}, "previousResultId": prev_rids[idx]},
            )
            _, resp = client.wait_response(rid, timeout_s=60.0)
            prev_rids[idx] = resp.get("result", {}).get("resultId", prev_rids[idx])
            client.notifications.clear()
            if step % sample_every == 0 or step == total_edits:
                rss, hwm = read_proc_rss_mib(client.pid)
                samples.append({"edit": step, "vm_rss_mib": round(rss, 2), "vm_hwm_mib": round(hwm, 2)})
                print(f"    [mem] edit={step} VmRSS={rss:.2f}MiB VmHWM={hwm:.2f}MiB", flush=True)
        wall_s = (time.perf_counter_ns() - t_start) / 1e9
    finally:
        _, final_max_rss = client.shutdown_and_close()

    # Steady-state window: edit 20 -> final edit.
    steady = [s for s in samples if s["edit"] >= 20]
    if len(steady) < 2:
        steady = samples
    rss_vals = [s["vm_rss_mib"] for s in steady]
    base_rss = steady[0]["vm_rss_mib"]
    end_rss = steady[-1]["vm_rss_mib"]
    min_rss = min(rss_vals)
    max_rss = max(rss_vals)
    drift_pct = ((end_rss - base_rss) / base_rss * 100.0) if base_rss > 0 else 0.0
    spread_pct = ((max_rss - min_rss) / base_rss * 100.0) if base_rss > 0 else 0.0
    span_edits = steady[-1]["edit"] - steady[0]["edit"]
    slope_kib_per_edit = (
        ((end_rss - base_rss) * 1024.0 / span_edits) if span_edits > 0 else 0.0
    )
    # Flat steady-state RSS within ±10%.
    passed = abs(drift_pct) <= 10.0 and spread_pct <= 10.0
    return {
        "id": 7,
        "name": f"Long edit session memory ({total_edits} sequential didChange edits, {len(docs)} files)",
        "target": "flat steady-state RSS +-10% (edit 20 -> end)",
        "total_edits": total_edits,
        "sample_every": sample_every,
        "files": [str(p.relative_to(REPO_ROOT)) for p in paths],
        "wall_s": round(wall_s, 3),
        "samples": samples,
        "steady_start_mib": round(base_rss, 2),
        "steady_end_mib": round(end_rss, 2),
        "steady_min_mib": round(min_rss, 2),
        "steady_max_mib": round(max_rss, 2),
        "drift_pct": round(drift_pct, 2),
        "spread_pct": round(spread_pct, 2),
        "slope_kib_per_edit": round(slope_kib_per_edit, 2),
        "wait4_peak_rss_mib": round(final_max_rss, 2),
        "status": "PASS" if passed else "MISS",
    }


def bench_8_kernels_corpus(
    check_bin: pathlib.Path,
    cache_dir: pathlib.Path,
    modular_dir: pathlib.Path,
) -> dict[str, Any]:
    """8. Kernels corpus (611 files): parallel wall time, errors, warnings, peak RSS."""
    target = modular_dir / "max" / "kernels" / "src"
    if not target.is_dir():
        return {
            "id": 8,
            "name": "Kernels corpus (611 files)",
            "target": "0 errors, <= 250 MiB RSS, <= 15 s parallel",
            "status": "SKIP",
            "error": f"missing corpus dir: {target}",
        }
    files, loc = count_files_and_loc(target)
    nproc = os.cpu_count() or 1
    include_roots = [
        modular_dir / "max" / "kernels" / "src",
        modular_dir / "max" / "kernels" / "src" / "graph_compiler",
        modular_dir / "max" / "mojo",
        modular_dir / "Mojo" / "stdlib",
    ]
    cmd = [str(check_bin), "--cache-dir", str(cache_dir)]
    for r in include_roots:
        cmd.extend(["-I", str(r)])
    cmd.extend(["--output-format", "json", str(target)])

    rc, stdout, stderr, wall_ms, peak_rss_mib = run_with_wait4(
        cmd, cwd=REPO_ROOT, timeout_s=300.0
    )
    errors, warnings, bad_json = count_json_diagnostics(stdout, stderr)
    wall_s = wall_ms / 1000.0
    loc_per_s = (loc / wall_s) if wall_s > 0 else 0.0
    passed = (
        rc == 0
        and errors == 0
        and peak_rss_mib <= 250.0
        and wall_s <= 15.0
    )
    return {
        "id": 8,
        "name": f"Kernels corpus ({files} files, {loc:,} LOC)",
        "target": "0 errors, <= 250 MiB RSS, <= 15 s parallel",
        "files": files,
        "loc": loc,
        "nproc": nproc,
        "exit_code": rc,
        "errors": errors,
        "warnings": warnings,
        "json_parse_failures": bad_json,
        "wall_s": round(wall_s, 3),
        "loc_per_s": round(loc_per_s, 1),
        "loc_per_s_per_core": round(loc_per_s / nproc, 1),
        "peak_rss_mib": round(peak_rss_mib, 2),
        "err_ok": errors == 0 and rc == 0,
        "rss_ok": peak_rss_mib <= 250.0,
        "time_ok": wall_s <= 15.0,
        "status": "PASS" if passed else "MISS",
        "stderr_tail": stderr[-300:] if stderr else "",
    }


# ---------------------------------------------------------------------------
# Pretty Printing & CLI
# ---------------------------------------------------------------------------


def print_summary(report: dict[str, Any]) -> None:
    print(f"=== mo-lsp v4 Opus §5 Benchmark Report (nproc={report['nproc']}) ===")
    print(f"mo-check:    {report['check_bin']} ({report['check_opt']})")
    print(f"mo-lsp:      {report['lsp_bin']} ({report['lsp_opt']})")
    print()
    for b in report["benchmarks"]:
        bid = b["id"]
        st = b["status"]
        print(f"[{st}] #{bid} {b['name']}  (target: {b['target']})")
        if bid == 1:
            h = b["hello_ok"]["latency_ms"]
            d = b["hello_first_diag"]["latency_ms"]
            print(f"      hello.mojo:      p50={h['p50']}ms p95={h['p95']}ms p99={h['p99']}ms max={h['max']}ms  rss_p50={b['hello_ok']['peak_rss_mib']['p50']}MiB")
            print(f"      hello_diag.mojo: p50={d['p50']}ms p95={d['p95']}ms p99={d['p99']}ms max={d['max']}ms  diags_ok={b['hello_first_diag']['runs_with_diag']}/{d['n']}")
        elif bid == 2:
            v = b["visible_first_pub_ms"]
            f = b["did_open_full_diag_ms"]
            sr = b["semantic_tokens_range_ms"]
            dp = b["pull_diag_first_ms"]
            print(f"      didOpen->visPub: p50={v['p50']}ms p95={v['p95']}ms p99={v['p99']}ms max={v['max']}ms  [{b['visible_status']}]")
            print(f"      didOpen->full:   p50={f['p50']}ms p95={f['p95']}ms p99={f['p99']}ms max={f['max']}ms  [{b['full_status']}]")
            print(f"      semTokens/range: p50={sr['p50']}ms p95={sr['p95']}ms p99={sr['p99']}ms max={sr['max']}ms")
            print(f"      pull barrier:    p50={dp['p50']}ms  unchanged p50={b['pull_diag_unchanged_ms']['p50']}ms  pubs={b.get('publish_counts', [])}")
            print(f"      peak RSS:        p50={b['peak_rss_mib']['p50']}MiB max={b['peak_rss_mib']['max']}MiB  vis_diags={b.get('visible_diag_counts', [])} full_diags={b['diag_counts']}")
        elif bid == 3:
            a = b["all_ms"]
            print(f"      all edits ({a['n']}):  p50={a['p50']}ms p95={a['p95']}ms p99={a['p99']}ms max={a['max']}ms")
            print(f"      ws p50={b['whitespace_ms']['p50']}ms  stmt p50={b['statement_ms']['p50']}ms  barrier_rtt_p50={b['barrier_rtt_baseline_ms']['p50']}ms  pub={b['publish_notifications_received']}")
        elif bid == 4:
            a = b["all_ms"]
            print(f"      all ({a['n']}):        p50={a['p50']}ms p95={a['p95']}ms p99={a['p99']}ms max={a['max']}ms")
            print(f"      intro p50={b['introduce_err_ms']['p50']}ms  fix p50={b['fix_err_ms']['p50']}ms  pub={b['publish_notifications_received']}/{a['n']}  err_diags={b['diag_count_on_error_sample']}")
        elif bid == 5:
            a = b["under_load_all_ms"]
            print(f"      all load ({a['n']}):   p50={a['p50']}ms p95={a['p95']}ms p99={a['p99']}ms max={a['max']}ms  errs={b['errors']}")
            for key, label in [
                ("under_load_completion_ms", "completion"),
                ("under_load_hover_ms", "hover"),
                ("under_load_signature_help_ms", "sigHelp"),
            ]:
                s = b[key]
                idle = b[key.replace("under_load_", "idle_")]
                print(f"      {label:11s}:    load p50={s['p50']}ms p99={s['p99']}ms max={s['max']}ms  | idle p50={idle['p50']}ms p99={idle['p99']}ms")
            if b["publish_diag_during_load_ms"]["n"] > 0:
                p = b["publish_diag_during_load_ms"]
                print(f"      pubDiag bg:      p50={p['p50']}ms p99={p['p99']}ms max={p['max']}ms (n={p['n']})")
        elif bid == 6:
            for lbl, cfg in b["configs"].items():
                print(
                    f"      -j {lbl:12s}: med={cfg['median_s']:.3f}s  "
                    f"{cfg['loc_per_s']:,.0f} LOC/s  {cfg['loc_per_s_per_core']:,.0f} LOC/s/core  "
                    f"10c~{cfg['scaled_10c_s']:.2f}s  rss={cfg['peak_rss_mib']:.1f}MiB  "
                    f"err={cfg['errors']} warn={cfg['warnings']}"
                )
            print(f"      scaling 4c/1c:   {b['scaling_4c_over_1c']}x")
        elif bid == 7:
            print(
                f"      edit 20->end:    {b['steady_start_mib']:.2f} -> {b['steady_end_mib']:.2f} MiB "
                f"(min={b['steady_min_mib']:.2f}, max={b['steady_max_mib']:.2f}, "
                f"drift={b['drift_pct']:+.2f}%, spread={b['spread_pct']:.2f}%, "
                f"slope={b['slope_kib_per_edit']:+.2f} KiB/edit, wall={b['wall_s']:.2f}s)"
            )
            pts = ", ".join(f"{s['edit']}:{s['vm_rss_mib']:.1f}" for s in b["samples"])
            print(f"      VmRSS samples:   {pts}")
        elif bid == 8:
            if b["status"] == "SKIP":
                print(f"      SKIP: {b.get('error')}")
            else:
                print(
                    f"      wall={b['wall_s']:.3f}s (nproc={b['nproc']})  "
                    f"rss={b['peak_rss_mib']:.2f}MiB  err={b['errors']} warn={b['warnings']}  "
                    f"{b['loc_per_s']:,.0f} LOC/s ({b['loc_per_s_per_core']:,.0f}/core)  "
                    f"[err:{'PASS' if b['err_ok'] else 'MISS'} rss:{'PASS' if b['rss_ok'] else 'MISS'} time:{'PASS' if b['time_ok'] else 'MISS'}]"
                )
    print()
    passed = sum(1 for b in report["benchmarks"] if b["status"] == "PASS")
    missed = sum(1 for b in report["benchmarks"] if b["status"] == "MISS")
    skipped = sum(1 for b in report["benchmarks"] if b["status"] == "SKIP")
    print(f"Summary: {passed} PASS, {missed} MISS, {skipped} SKIP")


def parse_args(argv: list[str]) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Run mo-lsp v4 Opus §5 performance benchmarks.")
    ap.add_argument("--check-bin", type=pathlib.Path, default=DEFAULT_CHECK_BIN)
    ap.add_argument("--lsp-bin", type=pathlib.Path, default=DEFAULT_LSP_BIN)
    ap.add_argument("--modular-dir", type=pathlib.Path, default=DEFAULT_MODULAR_DIR)
    ap.add_argument("--cache-dir", type=pathlib.Path, default=None, help="Override .moimg mmap cache dir")
    ap.add_argument("--only", type=str, default="", help="Comma-separated benchmark IDs (1-8)")
    ap.add_argument("--json-out", type=pathlib.Path, default=None, help="Write structured JSON report")
    ap.add_argument("--cold-runs", type=int, default=15)
    ap.add_argument("--open-runs", type=int, default=5)
    ap.add_argument("--body-edits", type=int, default=24)
    ap.add_argument("--syntax-cycles", type=int, default=12)
    ap.add_argument("--load-cycles", type=int, default=15)
    ap.add_argument("--batch-reps", type=int, default=3)
    ap.add_argument("--mem-edits", type=int, default=220)
    ap.add_argument("--mem-sample-every", type=int, default=20)
    return ap.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    if not args.check_bin.is_file():
        print(f"error: missing {args.check_bin}", file=sys.stderr)
        return 2
    if not args.lsp_bin.is_file():
        print(f"error: missing {args.lsp_bin}", file=sys.stderr)
        return 2

    only_set: set[int] | None = None
    if args.only.strip():
        only_set = {int(x.strip()) for x in args.only.split(",") if x.strip()}

    if args.cache_dir is not None:
        cache_dir = args.cache_dir
        cache_dir.mkdir(parents=True, exist_ok=True)
    else:
        xdg = os.environ.get("XDG_CACHE_HOME")
        base = pathlib.Path(xdg) if xdg else (pathlib.Path.home() / ".cache")
        cache_dir = base / "mo-lsp"
        cache_dir.mkdir(parents=True, exist_ok=True)

    check_body = REPO_ROOT / "src" / "mo_v4" / "sema_expr" / "check_body.mojo"
    mo_v4_dir = REPO_ROOT / "src" / "mo_v4"

    benchmarks: list[dict[str, Any]] = []
    runners = [
        (1, lambda: bench_1_cold_start(args.check_bin, cache_dir, args.cold_runs)),
        (2, lambda: bench_2_open_10k(args.lsp_bin, cache_dir, check_body, args.open_runs)),
        (3, lambda: bench_3_body_keystroke(args.lsp_bin, cache_dir, check_body, args.body_edits)),
        (4, lambda: bench_4_transient_syntax_error(args.lsp_bin, cache_dir, check_body, args.syntax_cycles)),
        (5, lambda: bench_5_interactive_under_load(args.lsp_bin, cache_dir, check_body, args.load_cycles)),
        (6, lambda: bench_6_batch_throughput(args.check_bin, cache_dir, mo_v4_dir, args.batch_reps)),
        (7, lambda: bench_7_memory_long_session(args.lsp_bin, cache_dir, args.mem_edits, args.mem_sample_every)),
        (8, lambda: bench_8_kernels_corpus(args.check_bin, cache_dir, args.modular_dir)),
    ]
    for bid, fn in runners:
        if only_set is not None and bid not in only_set:
            continue
        print(f"Running benchmark #{bid}...", flush=True)
        res = fn()
        benchmarks.append(res)
        print(f"  -> #{bid} [{res['status']}]", flush=True)

    report = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "nproc": os.cpu_count() or 1,
        "platform": sys.platform,
        "check_bin": str(args.check_bin),
        "lsp_bin": str(args.lsp_bin),
        "check_opt": check_opt_level(args.check_bin),
        "lsp_opt": check_opt_level(args.lsp_bin),
        "cache_dir": str(cache_dir),
        "benchmarks": benchmarks,
    }
    print()
    print_summary(report)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"JSON written to {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
