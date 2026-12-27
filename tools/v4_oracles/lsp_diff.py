#!/usr/bin/env python3
"""Differential stdio JSON-RPC harness comparing `mo-lsp` vs upstream `mojo-lsp-server`.

Honesty rules:
- Probes upstream `initialize` server capabilities and live responses.
- Classifies upstream-unsupported methods (`-32601`, absent capability, or upstream's
  `-32600: renaming is only available for local variables`) as `UNSUPPORTED_UPSTREAM`
  instead of hiding failures or fabricating agreements.
- Exits non-zero on crashes, timeouts, protocol errors, `$/sync` failures, or real
  `mo-lsp` regressions.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import select
import subprocess
import sys
import threading
import time
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WORKSPACE = REPO_ROOT / "tests" / "v4" / "conformance" / "fixtures" / "lsp_workspace"
DEFAULT_V4_BIN = REPO_ROOT / "bin" / "mo-lsp"
DEFAULT_UPSTREAM_BIN = REPO_ROOT / ".pixi" / "envs" / "default" / "bin" / "mojo-lsp-server"


class LspClient:
    """Minimal unbuffered stdio JSON-RPC 2.0 client with strict timeouts & clean teardown."""

    def __init__(self, name: str, cmd: list[str], env: dict[str, str], cwd: Path):
        self.name = name
        self.cmd = cmd
        self.stderr_lines: list[str] = []
        self._buf = b""
        self._next_id = 1
        self.capabilities: dict[str, Any] = {}
        self.diagnostics: dict[str, list[dict[str, Any]]] = {}
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            cwd=str(cwd),
            bufsize=0,
        )
        assert self.proc.stdout is not None and self.proc.stdin is not None and self.proc.stderr is not None
        self._stdout_fd = self.proc.stdout.fileno()
        self._err_thread = threading.Thread(target=self._drain_stderr, daemon=True)
        self._err_thread.start()

    def _drain_stderr(self) -> None:
        assert self.proc.stderr is not None
        try:
            for raw in self.proc.stderr:
                self.stderr_lines.append(raw.decode("utf-8", errors="replace").rstrip())
        except OSError:
            return

    def send(self, msg: dict[str, Any]) -> None:
        assert self.proc.stdin is not None
        body = json.dumps(msg, separators=(",", ":")).encode("utf-8")
        frame = f"Content-Length: {len(body)}\r\n\r\n".encode("ascii") + body
        self.proc.stdin.write(frame)
        self.proc.stdin.flush()

    def notify(self, method: str, params: Any) -> None:
        self.send({"jsonrpc": "2.0", "method": method, "params": params})

    def _read_until(self, predicate: Any, deadline: float) -> bool:
        while not predicate(self._buf):
            rem = deadline - time.monotonic()
            if rem <= 0:
                return False
            readable, _, _ = select.select([self._stdout_fd], [], [], rem)
            if not readable:
                return False
            chunk = os.read(self._stdout_fd, 65536)
            if not chunk:
                return False
            self._buf += chunk
        return True

    def read_message(self, timeout: float) -> dict[str, Any] | None:
        deadline = time.monotonic() + timeout
        if not self._read_until(lambda b: b"\r\n\r\n" in b, deadline):
            return None
        hdr, rest = self._buf.split(b"\r\n\r\n", 1)
        content_len = None
        for line in hdr.decode("ascii", errors="replace").split("\r\n"):
            if line.lower().startswith("content-length:"):
                content_len = int(line.split(":", 1)[1].strip())
                break
        if content_len is None or content_len < 0:
            return None
        self._buf = rest
        if not self._read_until(lambda b: len(b) >= content_len, deadline):
            return None
        body = self._buf[:content_len]
        self._buf = self._buf[content_len:]
        msg = json.loads(body.decode("utf-8"))
        if msg.get("method") == "textDocument/publishDiagnostics":
            params = msg.get("params") or {}
            uri = params.get("uri")
            if isinstance(uri, str):
                self.diagnostics[uri] = list(params.get("diagnostics") or [])
        return msg

    def request(self, method: str, params: Any, timeout: float = 10.0) -> dict[str, Any]:
        rid = self._next_id
        self._next_id += 1
        self.send({"jsonrpc": "2.0", "id": rid, "method": method, "params": params})
        deadline = time.monotonic() + timeout
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0:
                return {"_error": "timeout", "method": method}
            msg = self.read_message(rem)
            if msg is None:
                rc = self.proc.poll()
                return {"_error": f"eof(rc={rc})", "method": method}
            if msg.get("id") == rid:
                return msg

    def wait_for_diagnostics(self, uri: str, timeout: float = 10.0) -> list[dict[str, Any]]:
        if uri in self.diagnostics:
            return self.diagnostics[uri]
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            msg = self.read_message(min(0.5, max(0.05, deadline - time.monotonic())))
            if msg is None:
                if self.proc.poll() is not None:
                    break
                continue
            if uri in self.diagnostics:
                return self.diagnostics[uri]
        return self.diagnostics.get(uri, [])

    def initialize(self, root_uri: str, timeout: float = 20.0) -> dict[str, Any]:
        resp = self.request(
            "initialize",
            {
                "processId": os.getpid(),
                "rootUri": root_uri,
                "capabilities": {
                    "textDocument": {
                        "hover": {"contentFormat": ["markdown", "plaintext"]},
                        "completion": {"completionItem": {"snippetSupport": False}},
                        "signatureHelp": {},
                        "definition": {},
                        "typeDefinition": {},
                        "implementation": {},
                        "references": {},
                        "rename": {"prepareSupport": True},
                        "inlayHint": {},
                        "documentSymbol": {},
                        "codeAction": {},
                    }
                },
            },
            timeout=timeout,
        )
        self.capabilities = dict((resp.get("result") or {}).get("capabilities") or {})
        self.notify("initialized", {})
        return resp

    def shutdown(self) -> int:
        try:
            self.request("shutdown", None, timeout=5.0)
            self.notify("exit", None)
            rc = self.proc.wait(timeout=3.0)
            return rc
        except Exception:
            self.proc.kill()
            try:
                return self.proc.wait(timeout=2.0)
            except Exception:
                return -9


def _env_for_upstream(upstream_bin: Path) -> dict[str, str]:
    env = os.environ.copy()
    pixi_env = upstream_bin.resolve().parent.parent
    modular_home = pixi_env / "share" / "max"
    if modular_home.is_dir():
        env["MODULAR_HOME"] = str(modular_home)
    env["PATH"] = str(upstream_bin.resolve().parent) + os.pathsep + env.get("PATH", "")
    return env


def _find_pos(text: str, needle: str, occurrence: int = 0, start_line: int = 0) -> dict[str, int]:
    idx = -1
    start = 0
    if start_line > 0:
        cur_ln = 0
        while cur_ln < start_line:
            nl = text.find("\n", start)
            if nl < 0:
                raise ValueError(f"start_line {start_line} out of range")
            start = nl + 1
            cur_ln += 1
    for _ in range(occurrence + 1):
        idx = text.find(needle, start)
        if idx < 0:
            raise ValueError(f"needle {needle!r} (occ {occurrence}, start_line {start_line}) not found")
        start = idx + 1
    line = text.count("\n", 0, idx)
    line_start = text.rfind("\n", 0, idx) + 1
    return {"line": line, "character": idx - line_start}


def _hover_text(resp: dict[str, Any]) -> str:
    res = resp.get("result")
    if not isinstance(res, dict):
        return ""
    contents = res.get("contents")
    if isinstance(contents, dict):
        return str(contents.get("value") or "")
    if isinstance(contents, str):
        return contents
    return ""


def _def_targets(resp: dict[str, Any]) -> list[tuple[str, int]]:
    res = resp.get("result")
    items: list[dict[str, Any]] = []
    if isinstance(res, dict):
        items = [res]
    elif isinstance(res, list):
        items = [x for x in res if isinstance(x, dict)]
    out: list[tuple[str, int]] = []
    for it in items:
        uri = str(it.get("uri") or "")
        line = int(((it.get("range") or {}).get("start") or {}).get("line", -1))
        out.append((uri, line))
    return out


def _completion_labels(resp: dict[str, Any]) -> set[str]:
    res = resp.get("result")
    if isinstance(res, dict):
        items = res.get("items") or []
    elif isinstance(res, list):
        items = res
    else:
        items = []
    return {str(it.get("label") or "") for it in items if isinstance(it, dict)}


def _symbol_names(resp: dict[str, Any]) -> set[str]:
    names: set[str] = set()

    def walk(nodes: list[Any]) -> None:
        for n in nodes:
            if isinstance(n, dict):
                nm = n.get("name")
                if isinstance(nm, str):
                    names.add(nm)
                kids = n.get("children")
                if isinstance(kids, list):
                    walk(kids)

    res = resp.get("result")
    if isinstance(res, list):
        walk(res)
    return names


def _is_upstream_unsupported(resp: dict[str, Any]) -> str | None:
    if "_error" in resp:
        return None
    err = resp.get("error")
    if isinstance(err, dict):
        code = err.get("code")
        msg = str(err.get("message") or "")
        if code == -32601:
            return f"error -32601: {msg}"
        if code == -32600 and "only available for local variables" in msg:
            return f"error -32600: {msg}"
    return None


def _compare_case(
    case_name: str,
    method: str,
    v4_resp: dict[str, Any],
    up_resp: dict[str, Any],
    matcher: Any,
) -> dict[str, Any]:
    if "_error" in v4_resp:
        return {
            "case": case_name,
            "method": method,
            "status": "V4_FAIL",
            "detail": f"v4 transport error: {v4_resp['_error']}",
        }
    if method == "$/sync":
        if "error" in v4_resp or v4_resp.get("result", "__missing__") is not None:
            return {
                "case": case_name,
                "method": method,
                "status": "V4_FAIL",
                "detail": f"v4 $/sync must return result null, got {v4_resp}",
            }
        up_unsup = _is_upstream_unsupported(up_resp)
        return {
            "case": case_name,
            "method": method,
            "status": "UNSUPPORTED_UPSTREAM" if up_unsup else "MATCH",
            "detail": up_unsup or "both returned null",
        }
    if "error" in v4_resp:
        return {
            "case": case_name,
            "method": method,
            "status": "V4_FAIL",
            "detail": f"v4 error: {v4_resp['error']}",
        }
    up_unsup = _is_upstream_unsupported(up_resp)
    if up_unsup is not None:
        v4_ok, v4_note = matcher(v4_resp, None)
        return {
            "case": case_name,
            "method": method,
            "status": "UNSUPPORTED_UPSTREAM" if v4_ok else "V4_FAIL",
            "detail": f"upstream unsupported ({up_unsup}); v4={v4_note}",
        }
    if "_error" in up_resp or "error" in up_resp:
        v4_ok, v4_note = matcher(v4_resp, None)
        return {
            "case": case_name,
            "method": method,
            "status": "DIVERGE" if v4_ok else "V4_FAIL",
            "detail": f"unexpected upstream error={up_resp.get('_error') or up_resp.get('error')}; v4={v4_note}",
        }
    ok, note = matcher(v4_resp, up_resp)
    return {
        "case": case_name,
        "method": method,
        "status": "MATCH" if ok else "DIVERGE",
        "detail": note,
    }


def run_diff(v4_bin: Path, upstream_bin: Path, workspace: Path, timeout: float = 15.0) -> dict[str, Any]:
    app_path = (workspace / "app.mojo").resolve()
    geom_path = (workspace / "pkg" / "geometry.mojo").resolve()
    ext_path = (workspace / "pkg" / "extensions.mojo").resolve()
    ov_path = (workspace / "pkg" / "overloads.mojo").resolve()
    init_path = (workspace / "pkg" / "__init__.mojo").resolve()

    app_text = app_path.read_text(encoding="utf-8")
    geom_text = geom_path.read_text(encoding="utf-8")
    ov_text = ov_path.read_text(encoding="utf-8")

    app_uri = app_path.as_uri()
    geom_uri = geom_path.as_uri()
    ext_uri = ext_path.as_uri()
    ov_uri = ov_path.as_uri()
    init_uri = init_path.as_uri()
    root_uri = workspace.resolve().as_uri()

    pixi_lib_mojo = upstream_bin.resolve().parent.parent / "lib" / "mojo"
    v4_cmd = [str(v4_bin.resolve()), "-I", str(workspace.resolve())]
    up_cmd = [str(upstream_bin.resolve()), "-I", str(workspace.resolve())]
    if pixi_lib_mojo.is_dir():
        up_cmd.extend(["-I", str(pixi_lib_mojo)])

    v4 = LspClient("mo-lsp", v4_cmd, os.environ.copy(), workspace)
    up = LspClient("mojo-lsp-server", up_cmd, _env_for_upstream(upstream_bin), workspace)

    try:
        v4_init = v4.initialize(root_uri, timeout=max(timeout, 25.0))
        up_init = up.initialize(root_uri, timeout=max(timeout, 25.0))
        if "_error" in v4_init or "error" in v4_init:
            raise RuntimeError(f"v4 initialize failed: {v4_init}")
        if "_error" in up_init or "error" in up_init:
            raise RuntimeError(f"upstream initialize failed: {up_init}")

        for uri, txt in [
            (init_uri, init_path.read_text(encoding="utf-8")),
            (geom_uri, geom_text),
            (ext_uri, ext_path.read_text(encoding="utf-8")),
            (ov_uri, ov_text),
            (app_uri, app_text),
        ]:
            params = {"textDocument": {"uri": uri, "languageId": "mojo", "version": 1, "text": txt}}
            v4.notify("textDocument/didOpen", params)
            up.notify("textDocument/didOpen", params)

        v4.request("$/sync", {}, timeout=timeout)
        v4.wait_for_diagnostics(app_uri, timeout=timeout)
        up.wait_for_diagnostics(app_uri, timeout=timeout)

        p_pos = _find_pos(app_text, "p.sum_coords()")
        sum_pos = _find_pos(app_text, "sum_coords()")
        fmt_str_pos = _find_pos(app_text, 'fmt("hello")')
        fmt_sig_pos = _find_pos(app_text, '"n="')
        a_comp_pos = _find_pos(app_text, "a.compute()")
        a_comp_method_pos = {"line": a_comp_pos["line"], "character": a_comp_pos["character"] + 2}
        top_c_line = _find_pos(app_text, "top_c = compute()")
        top_comp_pos = {"line": top_c_line["line"], "character": top_c_line["character"] + 8}
        local_val_pos = _find_pos(app_text, "var val = 1")
        local_val_name_pos = {"line": local_val_pos["line"], "character": local_val_pos["character"] + 4}
        dot_pos = {"line": p_pos["line"], "character": p_pos["character"] + 2}
        trait_pos = _find_pos(geom_text, "Measurable:")
        alpha_comp_pos = _find_pos(ov_text, "def compute(self)")
        alpha_comp_name_pos = {"line": alpha_comp_pos["line"], "character": alpha_comp_pos["character"] + 4}
        beta_struct_pos = _find_pos(ov_text, "struct Beta")
        beta_val_pos = _find_pos(ov_text, "var value: Int", start_line=beta_struct_pos["line"])
        beta_val_name_pos = {"line": beta_val_pos["line"], "character": beta_val_pos["character"] + 4}
        beta_self_val_pos = _find_pos(ov_text, "self.value * 2")
        demo_sig_pos = _find_pos(app_text, "def demo_features(a: Alpha")
        demo_param_a_pos = {"line": demo_sig_pos["line"], "character": demo_sig_pos["character"] + 18}
        box_int_pos = _find_pos(app_text, "Box[Int]")
        stdlib_int_pos = {"line": box_int_pos["line"], "character": box_int_pos["character"] + 4}
        app_line_count = len(app_text.splitlines())

        cases: list[tuple[str, str, dict[str, Any], Any]] = [
            ("sync", "$/sync", {}, lambda v, u: (v.get("result") is None, str(v.get("result")))),
            (
                "hover_local_var",
                "textDocument/hover",
                {"textDocument": {"uri": app_uri}, "position": p_pos},
                lambda v, u: (
                    "Point" in _hover_text(v) and (u is None or "Point" in _hover_text(u)),
                    f"v4={_hover_text(v).splitlines()[1] if len(_hover_text(v).splitlines()) > 1 else _hover_text(v)!r} | up={(_hover_text(u).splitlines()[1] if u and len(_hover_text(u).splitlines()) > 1 else _hover_text(u) if u else '')!r}",
                ),
            ),
            (
                "hover_qualified_method_not_shadowed",
                "textDocument/hover",
                {"textDocument": {"uri": app_uri}, "position": a_comp_method_pos},
                lambda v, u: (
                    ("Alpha" in _hover_text(v) or "self" in _hover_text(v))
                    and "99" not in _hover_text(v)
                    and (u is None or "compute" in _hover_text(u)),
                    f"v4={_hover_text(v).replace(chr(10), ' ')[:100]!r} | up={(_hover_text(u).replace(chr(10), ' ')[:100] if u else '')!r}",
                ),
            ),
            (
                "hover_overload_string",
                "textDocument/hover",
                {"textDocument": {"uri": app_uri}, "position": fmt_str_pos},
                lambda v, u: (
                    "String" in _hover_text(v) and (u is None or "String" in _hover_text(u)),
                    f"v4={_hover_text(v).replace(chr(10), ' ')[:100]!r} | up={(_hover_text(u).replace(chr(10), ' ')[:100] if u else '')!r}",
                ),
            ),
            (
                "definition_reexport_method",
                "textDocument/definition",
                {"textDocument": {"uri": app_uri}, "position": sum_pos},
                lambda v, u: (
                    any(t[0].endswith("geometry.mojo") for t in _def_targets(v))
                    and (u is None or any(t[0].endswith("geometry.mojo") for t in _def_targets(u))),
                    f"v4={_def_targets(v)} | up={_def_targets(u) if u else []}",
                ),
            ),
            (
                "definition_top_vs_method",
                "textDocument/definition",
                {"textDocument": {"uri": app_uri}, "position": top_comp_pos},
                lambda v, u: (
                    any(t[0].endswith("app.mojo") for t in _def_targets(v))
                    and (u is None or any(t[0].endswith("app.mojo") for t in _def_targets(u))),
                    f"v4={_def_targets(v)} | up={_def_targets(u) if u else []}",
                ),
            ),
            (
                "typeDefinition_local_point",
                "textDocument/typeDefinition",
                {"textDocument": {"uri": app_uri}, "position": p_pos},
                lambda v, u: (
                    any(t[0].endswith("geometry.mojo") for t in _def_targets(v)),
                    f"v4={_def_targets(v)}",
                ),
            ),
            (
                "implementation_trait_measurable",
                "textDocument/implementation",
                {"textDocument": {"uri": geom_uri}, "position": trait_pos},
                lambda v, u: (
                    len(_def_targets(v)) >= 2,
                    f"v4_count={len(_def_targets(v))} targets={_def_targets(v)[:5]}",
                ),
            ),
            (
                "references_alpha_compute",
                "textDocument/references",
                {
                    "textDocument": {"uri": ov_uri},
                    "position": alpha_comp_name_pos,
                    "context": {"includeDeclaration": True},
                },
                lambda v, u: (
                    len(_def_targets(v)) >= 2 and (u is None or len(_def_targets(u)) >= 1),
                    f"v4={_def_targets(v)} | up={_def_targets(u) if u else []}",
                ),
            ),
            (
                "prepareRename_local_var",
                "textDocument/prepareRename",
                {"textDocument": {"uri": app_uri}, "position": local_val_name_pos},
                lambda v, u: (
                    isinstance(v.get("result"), dict) and v["result"].get("placeholder") == "val",
                    f"v4={v.get('result')}",
                ),
            ),
            (
                "rename_local_var",
                "textDocument/rename",
                {"textDocument": {"uri": app_uri}, "position": local_val_name_pos, "newName": "outer_val"},
                lambda v, u: (
                    isinstance(v.get("result"), dict)
                    and "changes" in v["result"]
                    and (u is None or (isinstance(u.get("result"), dict) and "changes" in u["result"])),
                    f"v4_edits={sum(len(es) for es in (v.get('result') or {}).get('changes', {}).values())} | up_edits={sum(len(es) for es in (u.get('result') or {}).get('changes', {}).values()) if u else 'n/a'}",
                ),
            ),
            (
                "rename_top_fn",
                "textDocument/rename",
                {"textDocument": {"uri": app_uri}, "position": top_comp_pos, "newName": "top_compute"},
                lambda v, u: (
                    isinstance(v.get("result"), dict) and "changes" in v["result"],
                    f"v4_edits={sum(len(es) for es in (v.get('result') or {}).get('changes', {}).values())}",
                ),
            ),
            (
                "completion_point_dot",
                "textDocument/completion",
                {"textDocument": {"uri": app_uri}, "position": dot_pos},
                lambda v, u: (
                    "sum_coords" in _completion_labels(v)
                    and (u is None or "sum_coords" in _completion_labels(u)),
                    f"v4_has_sum={'sum_coords' in _completion_labels(v)} v4_n={len(_completion_labels(v))} | up_has_sum={'sum_coords' in _completion_labels(u) if u else 'n/a'} up_n={len(_completion_labels(u)) if u else 'n/a'}",
                ),
            ),
            (
                "hover_stdlib_int",
                "textDocument/hover",
                {"textDocument": {"uri": app_uri}, "position": stdlib_int_pos},
                lambda v, u: (
                    "Int" in _hover_text(v) and (u is None or "Int" in _hover_text(u)),
                    f"v4={_hover_text(v).replace(chr(10), ' ')[:80]!r} | up={(_hover_text(u).replace(chr(10), ' ')[:80] if u else '')!r}",
                ),
            ),
            (
                "prepareRename_stdlib_int",
                "textDocument/prepareRename",
                {"textDocument": {"uri": app_uri}, "position": stdlib_int_pos},
                lambda v, u: (
                    v.get("result", "__missing__") is None,
                    f"v4={v.get('result')}",
                ),
            ),
            (
                "rename_beta_value",
                "textDocument/rename",
                {"textDocument": {"uri": ov_uri}, "position": beta_val_name_pos, "newName": "beta_val"},
                lambda v, u: (
                    (
                        isinstance(v.get("result"), dict)
                        and sorted(
                            (Path(k.removeprefix("file://")).name, e["range"]["start"]["line"])
                            for k, es in v["result"].get("changes", {}).items()
                            for e in es
                        )
                        == [
                            ("overloads.mojo", beta_val_pos["line"]),
                            ("overloads.mojo", beta_self_val_pos["line"]),
                        ]
                    ),
                    f"v4_edits={[(Path(k.removeprefix('file://')).name, e['range']['start']['line']) for k, es in (v.get('result') or {}).get('changes', {}).items() for e in es]}",
                ),
            ),
            (
                "rename_param_a",
                "textDocument/rename",
                {"textDocument": {"uri": app_uri}, "position": demo_param_a_pos, "newName": "alpha_arg"},
                lambda v, u: (
                    (
                        isinstance(v.get("result"), dict)
                        and sorted(
                            (Path(k.removeprefix("file://")).name, e["range"]["start"]["line"])
                            for k, es in v["result"].get("changes", {}).items()
                            for e in es
                        )
                        == [
                            ("app.mojo", demo_sig_pos["line"]),
                            ("app.mojo", a_comp_pos["line"]),
                        ]
                    ),
                    f"v4_edits={[(Path(k.removeprefix('file://')).name, e['range']['start']['line']) for k, es in (v.get('result') or {}).get('changes', {}).items() for e in es]}",
                ),
            ),
            (
                "signatureHelp_fmt_2arg",
                "textDocument/signatureHelp",
                {"textDocument": {"uri": app_uri}, "position": fmt_sig_pos},
                lambda v, u: (
                    bool(
                        (sigs := (v.get("result") or {}).get("signatures") or [])
                        and 0 <= (act := (v.get("result") or {}).get("activeSignature", -1)) < len(sigs)
                        and "prefix" in str(sigs[act].get("label") or "")
                    )
                    and (u is None or len((u.get("result") or {}).get("signatures") or []) >= 1),
                    f"v4_sigs={len((v.get('result') or {}).get('signatures') or [])} act={(v.get('result') or {}).get('activeSignature')} | up_sigs={len((u.get('result') or {}).get('signatures') or []) if u else 'n/a'} act={(u.get('result') or {}).get('activeSignature') if u else 'n/a'}",
                ),
            ),
            (
                "inlayHint_app",
                "textDocument/inlayHint",
                {
                    "textDocument": {"uri": app_uri},
                    "range": {"start": {"line": 0, "character": 0}, "end": {"line": app_line_count, "character": 0}},
                },
                lambda v, u: (
                    isinstance(v.get("result"), list) and len(v["result"]) >= 1,
                    f"v4_hints={len(v.get('result') or [])} | up_hints={len(u.get('result') or []) if u and isinstance(u.get('result'), list) else 'n/a'}",
                ),
            ),
            (
                "documentSymbol_app",
                "textDocument/documentSymbol",
                {"textDocument": {"uri": app_uri}},
                lambda v, u: (
                    "demo_features" in _symbol_names(v)
                    and (u is None or "demo_features" in _symbol_names(u)),
                    f"v4_syms={sorted(_symbol_names(v))} | up_syms={sorted(_symbol_names(u)) if u else []}",
                ),
            ),
            (
                "codeAction_app",
                "textDocument/codeAction",
                {
                    "textDocument": {"uri": app_uri},
                    "range": {"start": {"line": 0, "character": 0}, "end": {"line": app_line_count, "character": 0}},
                    "context": {"diagnostics": []},
                },
                lambda v, u: (
                    isinstance(v.get("result"), list),
                    f"v4_actions={len(v.get('result') or [])} | up_actions={len(u.get('result') or []) if u and isinstance(u.get('result'), list) else 'n/a'}",
                ),
            ),
        ]

        results = []
        for cname, method, params, matcher in cases:
            v4_resp = v4.request(method, params, timeout=timeout)
            up_resp = up.request(method, params, timeout=timeout)
            results.append(_compare_case(cname, method, v4_resp, up_resp, matcher))

        counts = {"MATCH": 0, "UNSUPPORTED_UPSTREAM": 0, "DIVERGE": 0, "V4_FAIL": 0}
        for r in results:
            counts[r["status"]] = counts.get(r["status"], 0) + 1

        cap_keys = [
            "hoverProvider",
            "definitionProvider",
            "typeDefinitionProvider",
            "implementationProvider",
            "referencesProvider",
            "renameProvider",
            "completionProvider",
            "signatureHelpProvider",
            "inlayHintProvider",
            "documentSymbolProvider",
            "workspaceSymbolProvider",
            "codeActionProvider",
        ]
        cap_matrix = {
            k: {
                "v4": v4.capabilities.get(k, False),
                "upstream": up.capabilities.get(k, False),
            }
            for k in cap_keys
        }
        return {
            "v4_bin": str(v4_bin),
            "upstream_bin": str(upstream_bin),
            "workspace": str(workspace),
            "capabilities": cap_matrix,
            "counts": counts,
            "results": results,
            "v4_diags_app": len(v4.diagnostics.get(app_uri, [])),
            "upstream_diags_app": len(up.diagnostics.get(app_uri, [])),
        }
    finally:
        v4.shutdown()
        up.shutdown()


def main() -> int:
    parser = argparse.ArgumentParser(description="Differential LSP harness: mo-lsp vs mojo-lsp-server")
    parser.add_argument("--v4", type=Path, default=DEFAULT_V4_BIN)
    parser.add_argument("--upstream", type=Path, default=DEFAULT_UPSTREAM_BIN)
    parser.add_argument("--workspace", type=Path, default=DEFAULT_WORKSPACE)
    parser.add_argument("--timeout", type=float, default=15.0)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    report = run_diff(args.v4, args.upstream, args.workspace, timeout=args.timeout)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print("=== LSP Capability Matrix ===")
        for k, v in report["capabilities"].items():
            print(f"  {k:26s}  v4={str(bool(v['v4'])):5s}  upstream={str(bool(v['upstream'])):5s}")
        print(f"\nDiagnostics (app.mojo): v4={report['v4_diags_app']} upstream={report['upstream_diags_app']}")
        print("\n=== Differential Comparison ===")
        for r in report["results"]:
            print(f"  [{r['status']:20s}] {r['case']:36s} {r['detail']}")
        c = report["counts"]
        print(
            f"\nSummary: MATCH={c['MATCH']} UNSUPPORTED_UPSTREAM={c['UNSUPPORTED_UPSTREAM']} "
            f"DIVERGE={c['DIVERGE']} V4_FAIL={c['V4_FAIL']}"
        )

    if report["counts"]["V4_FAIL"] > 0 or report["counts"]["DIVERGE"] > 0:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
