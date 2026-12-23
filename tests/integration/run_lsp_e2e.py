#!/usr/bin/env python3
"""End-to-end stdio JSON-RPC 2.0 session + warm body-edit latency + fuzz-edit harness for `bin/mo-lsp`."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any
from urllib.parse import quote

REPO_ROOT = Path(__file__).resolve().parents[2]
LSP_BIN = REPO_ROOT / "bin" / "mo-lsp"


def path_to_uri(path: Path) -> str:
    return "file://" + quote(str(path.resolve()), safe="/:")


class LspClient:
    """Minimal blocking JSON-RPC 2.0 stdio client driving live `./bin/mo-lsp`."""

    def __init__(self, bin_path: Path, extra_args: list[str] | None = None):
        cmd = [str(bin_path), *(extra_args or [])]
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self._next_id = 1
        self.notifications: list[dict[str, Any]] = []

    def send_raw_bytes(self, raw: bytes) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(raw)
        self.proc.stdin.flush()

    def send_frame(self, payload_bytes: bytes) -> None:
        hdr = f"Content-Length: {len(payload_bytes)}\r\n\r\n".encode("ascii")
        self.send_raw_bytes(hdr + payload_bytes)

    def send_message(self, obj: dict[str, Any]) -> None:
        raw = json.dumps(obj, separators=(",", ":")).encode("utf-8")
        self.send_frame(raw)

    def send_request(self, method: str, params: Any = None) -> int:
        req_id = self._next_id
        self._next_id += 1
        msg: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            msg["params"] = params
        self.send_message(msg)
        return req_id

    def send_notification(self, method: str, params: Any = None) -> None:
        msg: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            msg["params"] = params
        self.send_message(msg)

    def read_message(self) -> dict[str, Any]:
        assert self.proc.stdout is not None
        headers: dict[str, str] = {}
        while True:
            line = self.proc.stdout.readline()
            if not line:
                stderr_out = (
                    self.proc.stderr.read().decode("utf-8", errors="replace")
                    if self.proc.stderr
                    else ""
                )
                raise RuntimeError(
                    f"Unexpected EOF from mo-lsp (rc={self.proc.poll()}): {stderr_out}"
                )
            if line in (b"\r\n", b"\n"):
                break
            decoded = line.decode("ascii", errors="replace").strip()
            if ":" in decoded:
                k, v = decoded.split(":", 1)
                headers[k.strip().lower()] = v.strip()
        clen = int(headers["content-length"])
        body = self.proc.stdout.read(clen)
        if len(body) != clen:
            raise RuntimeError(f"Short body read: got {len(body)}, expected {clen}")
        return json.loads(body.decode("utf-8"))

    def request(self, method: str, params: Any = None) -> dict[str, Any]:
        req_id = self.send_request(method, params)
        while True:
            msg = self.read_message()
            if msg.get("id") == req_id:
                return msg
            self.notifications.append(msg)

    def wait_for_publish_diagnostics(self, uri: str) -> dict[str, Any]:
        for idx, n in enumerate(self.notifications):
            if (
                n.get("method") == "textDocument/publishDiagnostics"
                and n.get("params", {}).get("uri") == uri
            ):
                return self.notifications.pop(idx)
        while True:
            msg = self.read_message()
            if (
                msg.get("method") == "textDocument/publishDiagnostics"
                and msg.get("params", {}).get("uri") == uri
            ):
                return msg
            self.notifications.append(msg)

    def shutdown_and_exit(self) -> int:
        resp = self.request("shutdown", None)
        assert "error" not in resp, f"shutdown returned error: {resp}"
        assert resp.get("result") is None, f"shutdown result must be null: {resp}"
        self.send_notification("exit")
        rc = self.proc.wait(timeout=10)
        return rc

    def close(self) -> None:
        if self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait(timeout=5)


def run_full_session_and_latency_test(bin_path: Path) -> list[float]:
    with tempfile.TemporaryDirectory(prefix="mo_lsp_e2e_") as tmp:
        ws = Path(tmp)
        helper_path = ws / "helper.mojo"
        main_path = ws / "main.mojo"

        helper_src = (
            "struct Point:\n"
            '    """A 2D point."""\n'
            "    var x: Int\n"
            "    var y: Int\n"
            "\n"
            "    def __init__(out self, x: Int, y: Int):\n"
            "        self.x = x\n"
            "        self.y = y\n"
            "\n"
            "    def sum(self) -> Int:\n"
            "        return self.x + self.y\n"
            "\n"
            "def scale(a: Int, factor: Int = 2) -> Int:\n"
            '    """Multiply a by factor."""\n'
            "    return a * factor\n"
        )
        main_src = (
            "from helper import Point, scale\n"
            "\n"
            "def compute(n: Int) -> Int:\n"
            "    var p = Point(n, 3)\n"
            "    var xs: List[Int] = [p.x, p.y]\n"
            "    xs.append(scale(p.sum(), 4))\n"
            "    return len(xs)\n"
        )
        helper_path.write_text(helper_src, encoding="utf-8")
        main_path.write_text(main_src, encoding="utf-8")

        helper_uri = path_to_uri(helper_path)
        main_uri = path_to_uri(main_path)

        client = LspClient(bin_path, ["-I", str(ws)])
        try:
            # 1. initialize
            init_resp = client.request(
                "initialize",
                {
                    "processId": os.getpid(),
                    "rootUri": path_to_uri(ws),
                    "capabilities": {},
                },
            )
            assert "result" in init_resp, f"initialize failed: {init_resp}"
            caps = init_resp["result"]["capabilities"]
            assert caps["hoverProvider"] is True
            assert caps["definitionProvider"] is True
            assert caps["referencesProvider"] is True
            assert "." in caps["completionProvider"]["triggerCharacters"]
            assert "(" in caps["completionProvider"]["triggerCharacters"]
            assert "(" in caps["signatureHelpProvider"]["triggerCharacters"]
            assert "," in caps["signatureHelpProvider"]["triggerCharacters"]

            client.send_notification("initialized", {})

            # 2. didOpen helper.mojo & main.mojo -> publishDiagnostics (0 errors)
            client.send_notification(
                "textDocument/didOpen",
                {
                    "textDocument": {
                        "uri": helper_uri,
                        "languageId": "mojo",
                        "version": 1,
                        "text": helper_src,
                    }
                },
            )
            pub_h = client.wait_for_publish_diagnostics(helper_uri)
            assert pub_h["params"]["diagnostics"] == [], f"unexpected helper diags: {pub_h}"

            client.send_notification(
                "textDocument/didOpen",
                {
                    "textDocument": {
                        "uri": main_uri,
                        "languageId": "mojo",
                        "version": 1,
                        "text": main_src,
                    }
                },
            )
            pub_m = client.wait_for_publish_diagnostics(main_uri)
            assert pub_m["params"]["diagnostics"] == [], f"unexpected main diags: {pub_m}"

            # 3. hover on `scale` (line 5, char 15) and stdlib `List` (line 4, char 13)
            hov_scale = client.request(
                "textDocument/hover",
                {"textDocument": {"uri": main_uri}, "position": {"line": 5, "character": 15}},
            )
            assert "def scale(" in hov_scale["result"]["contents"]["value"], hov_scale

            hov_list = client.request(
                "textDocument/hover",
                {"textDocument": {"uri": main_uri}, "position": {"line": 4, "character": 13}},
            )
            assert "struct List" in hov_list["result"]["contents"]["value"], hov_list

            # 4. definition on `scale` -> helper.mojo, and on `List` -> mojoc:// + virtualDocument
            def_scale = client.request(
                "textDocument/definition",
                {"textDocument": {"uri": main_uri}, "position": {"line": 5, "character": 15}},
            )
            assert def_scale["result"]["uri"] == helper_uri, def_scale

            def_list = client.request(
                "textDocument/definition",
                {"textDocument": {"uri": main_uri}, "position": {"line": 4, "character": 13}},
            )
            vuri = def_list["result"]["uri"]
            assert vuri.startswith("mojoc://"), def_list

            vdoc = client.request("mo-lsp/virtualDocument", {"uri": vuri})
            assert "struct List" in vdoc["result"]["content"], vdoc

            # 5. references on `scale` -> hits both helper.mojo and main.mojo
            refs = client.request(
                "textDocument/references",
                {
                    "textDocument": {"uri": main_uri},
                    "position": {"line": 5, "character": 15},
                    "context": {"includeDeclaration": True},
                },
            )
            ref_uris = {r["uri"] for r in refs["result"]}
            assert helper_uri in ref_uris and main_uri in ref_uris, refs

            # 6. completion (lexical scope inside compute)
            comp = client.request(
                "textDocument/completion",
                {"textDocument": {"uri": main_uri}, "position": {"line": 6, "character": 15}},
            )
            comp_labels = {it["label"] for it in comp["result"]}
            assert "xs" in comp_labels and "p" in comp_labels, comp_labels

            # 7. signatureHelp inside `scale(p.sum(), 4)` (line 5, char 28 -> param 1)
            sigh = client.request(
                "textDocument/signatureHelp",
                {"textDocument": {"uri": main_uri}, "position": {"line": 5, "character": 28}},
            )
            assert sigh["result"] is not None, sigh
            assert sigh["result"]["activeParameter"] == 1, sigh

            # 8. Measure WARM body-only edit diagnostic turnaround over live stdio pipes!
            body_edit_ms: list[float] = []
            ver = 2
            for trial in range(3):
                # Introduce a type mismatch inside `compute` body (line 6: `return len(xs)` -> `return "err"`)
                t0 = time.perf_counter()
                client.send_notification(
                    "textDocument/didChange",
                    {
                        "textDocument": {"uri": main_uri, "version": ver},
                        "contentChanges": [
                            {
                                "range": {
                                    "start": {"line": 6, "character": 11},
                                    "end": {"line": 6, "character": 18},
                                },
                                "text": '"err"',
                            }
                        ],
                    },
                )
                pub_err = client.wait_for_publish_diagnostics(main_uri)
                dt_err_ms = (time.perf_counter() - t0) * 1000.0
                assert len(pub_err["params"]["diagnostics"]) >= 1, pub_err
                body_edit_ms.append(dt_err_ms)
                ver += 1

                # Fix body back (`return "err"` -> `return len(xs)`)
                t1 = time.perf_counter()
                client.send_notification(
                    "textDocument/didChange",
                    {
                        "textDocument": {"uri": main_uri, "version": ver},
                        "contentChanges": [
                            {
                                "range": {
                                    "start": {"line": 6, "character": 11},
                                    "end": {"line": 6, "character": 16},
                                },
                                "text": "len(xs)",
                            }
                        ],
                    },
                )
                pub_fix = client.wait_for_publish_diagnostics(main_uri)
                dt_fix_ms = (time.perf_counter() - t1) * 1000.0
                assert pub_fix["params"]["diagnostics"] == [], pub_fix
                body_edit_ms.append(dt_fix_ms)
                ver += 1

            # 9. Signature edit on helper.mojo -> main.mojo re-checks & publishes error
            helper_sig_changed = helper_src.replace(
                "def scale(a: Int, factor: Int = 2) -> Int:",
                "def scale(a: String, factor: Int = 2) -> Int:",
            )
            client.send_notification(
                "textDocument/didChange",
                {
                    "textDocument": {"uri": helper_uri, "version": 2},
                    "contentChanges": [{"text": helper_sig_changed}],
                },
            )
            pub_sig_m = client.wait_for_publish_diagnostics(main_uri)
            assert len(pub_sig_m["params"]["diagnostics"]) >= 1, (
                f"expected main.mojo error after helper signature edit: {pub_sig_m}"
            )

            # 10. didClose clears diagnostics
            client.send_notification(
                "textDocument/didClose", {"textDocument": {"uri": main_uri}}
            )
            pub_close = client.wait_for_publish_diagnostics(main_uri)
            assert pub_close["params"]["diagnostics"] == [], pub_close

            # 11. Clean shutdown + exit code 0
            rc = client.shutdown_and_exit()
            assert rc == 0, f"expected exit code 0 after shutdown, got {rc}"
            return body_edit_ms
        finally:
            client.close()


def run_fuzz_edit_robustness_test(bin_path: Path) -> int:
    """Fire 60+ rapid malformed/truncated/unclosed-delim/garbage-UTF-8 edits + queries
    at live `./bin/mo-lsp` and prove ZERO crashes, ZERO aborts, and clean exit 0."""
    fuzz_buffers = [
        "def f(x: Int) -> Int:\n    return x.\n",
        "def f(x: Int) -> Int:\n    var a = (\n",
        "def f(x: Int) -> Int:\n    var a = [1, 2, (\n    var b = {x:\n",
        "struct Broken[\n    var x:\n    def m(self, \n",
        "from import \nimport ..\ndef (\n",
        "def f() -> :\n    if :\n        match :\n            case .:\n",
        "def f() -> Int:\n    return (((((((((((((((\n",
        "comptime X = \nstruct S(Trait1 & ):\n    def __init__(out self, x: ):\n",
        'def f() -> String:\n    return "unterminated string with emoji 😀\n',
        "def f():\n    var x = 0xZZZ\n    var y = 1e+\n    var z = . \n",
        "def 😀(x: Int) -> Int:\n    return x + 1\n",
        "def f(x: Int) -> Int:\n    return x\n" + "((([" * 20 + "\n",
        "",
        "   \n\t\n   ",
        "@@decorator_only\n",
        "trait T:\n    def m[A: , *Ts: ](mut self, *args, **kwargs) raises -> :\n",
        "def f():\n    try:\n        pass\n    except as :\n    finally:\n",
        "def f():\n    with x as :\n        for a, ref b in :\n",
        "enum E:\n    case\n    case a(\nunion U:\n    case\n",
        "def f(x: Int) -> Int:\n    var y = x.\n    var z: Int = .\n    return f(1, \n",
    ]

    with tempfile.TemporaryDirectory(prefix="mo_lsp_fuzz_") as tmp:
        ws = Path(tmp)
        fuzz_path = ws / "fuzz.mojo"
        base_src = "def ok(x: Int) -> Int:\n    return x + 1\n"
        fuzz_path.write_text(base_src, encoding="utf-8")
        fuzz_uri = path_to_uri(fuzz_path)

        client = LspClient(bin_path, ["-I", str(ws)])
        try:
            init_resp = client.request(
                "initialize",
                {"processId": os.getpid(), "rootUri": path_to_uri(ws), "capabilities": {}},
            )
            assert "result" in init_resp
            client.send_notification("initialized", {})
            client.send_notification(
                "textDocument/didOpen",
                {
                    "textDocument": {
                        "uri": fuzz_uri,
                        "languageId": "mojo",
                        "version": 1,
                        "text": base_src,
                    }
                },
            )
            _ = client.wait_for_publish_diagnostics(fuzz_uri)

            fuzz_count = 0
            ver = 2

            # 1. Malformed raw JSON + raw invalid UTF-8 bytes inside Content-Length frame
            bad_raw_payloads = [
                b"{not valid json",
                b'{"jsonrpc":"2.0","id":999,"method":"textDocument/hover","params":{"bad":\xff\xfe}}',
                b"[]",
                b'{"jsonrpc":"2.0","id":998,"method":"unknown/method"}',
            ]
            for raw_p in bad_raw_payloads:
                client.send_frame(raw_p)
                resp = client.read_message()
                assert "error" in resp, f"expected JSON-RPC error for bad payload: {resp}"
                fuzz_count += 1

            # 2. 3 rounds x 20 malformed buffers = 60 rapid didChange + query cycles!
            for round_idx in range(3):
                for idx, buf in enumerate(fuzz_buffers):
                    # Alternate full-doc & out-of-bounds/incremental UTF-16 edits
                    if (round_idx + idx) % 3 == 0:
                        changes: list[dict[str, Any]] = [
                            {
                                "range": {
                                    "start": {"line": 0, "character": 0},
                                    "end": {"line": 999, "character": 999},
                                },
                                "text": buf,
                            }
                        ]
                    else:
                        changes = [{"text": buf}]

                    client.send_notification(
                        "textDocument/didChange",
                        {
                            "textDocument": {"uri": fuzz_uri, "version": ver},
                            "contentChanges": changes,
                        },
                    )
                    ver += 1
                    fuzz_count += 1

                    # Fire hover, completion, signatureHelp at edge positions on every edit
                    pos = {"line": min(1, buf.count("\n")), "character": 12}
                    h_resp = client.request(
                        "textDocument/hover",
                        {"textDocument": {"uri": fuzz_uri}, "position": pos},
                    )
                    assert "id" in h_resp and "error" not in h_resp, h_resp

                    c_resp = client.request(
                        "textDocument/completion",
                        {"textDocument": {"uri": fuzz_uri}, "position": pos},
                    )
                    assert "result" in c_resp and isinstance(c_resp["result"], list), c_resp

                    s_resp = client.request(
                        "textDocument/signatureHelp",
                        {"textDocument": {"uri": fuzz_uri}, "position": pos},
                    )
                    assert "id" in s_resp and "error" not in s_resp, s_resp

            # 3. Verify clean recovery back to valid code + zero errors!
            client.notifications.clear()
            client.send_notification(
                "textDocument/didChange",
                {
                    "textDocument": {"uri": fuzz_uri, "version": ver},
                    "contentChanges": [{"text": base_src}],
                },
            )
            pub_rec = client.wait_for_publish_diagnostics(fuzz_uri)
            assert pub_rec["params"]["diagnostics"] == [], pub_rec

            rc = client.shutdown_and_exit()
            assert rc == 0, f"expected clean exit 0 after fuzzing, got {rc}"
            return fuzz_count
        finally:
            client.close()


def run_exit_without_shutdown_test(bin_path: Path) -> None:
    client = LspClient(bin_path)
    try:
        client.send_notification("exit")
        rc = client.proc.wait(timeout=10)
        assert rc == 1, f"expected exit code 1 without prior shutdown, got {rc}"
    finally:
        client.close()


def main() -> int:
    bin_path = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else LSP_BIN
    if not bin_path.is_file():
        print(f"error: LSP binary not found: {bin_path}", file=sys.stderr)
        return 1

    body_edit_ms = run_full_session_and_latency_test(bin_path)
    sorted_ms = sorted(body_edit_ms)
    median_ms = sorted_ms[len(sorted_ms) // 2]
    min_ms = sorted_ms[0]
    max_ms = sorted_ms[-1]

    fuzz_count = run_fuzz_edit_robustness_test(bin_path)
    run_exit_without_shutdown_test(bin_path)

    print(
        f"LSP E2E PASSED: full session OK | "
        f"warm body-edit turnaround: median={median_ms:.2f}ms min={min_ms:.2f}ms max={max_ms:.2f}ms "
        f"(all={[round(x, 2) for x in body_edit_ms]}) | "
        f"fuzz-edit robustness: {fuzz_count} malformed edits/frames, 0 crashes/aborts, exit=0"
    )
    if median_ms >= 50.0:
        print(
            f"error: warm body-edit diagnostic turnaround {median_ms:.2f}ms exceeded 50ms budget",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
