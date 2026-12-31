#!/usr/bin/env python3
"""End-to-end LSP semantic parity & burst-latency suite against `bin/mo-lsp`."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "tools" / "v4_oracles"))

from lsp_diff import (  # noqa: E402
    DEFAULT_UPSTREAM_BIN,
    DEFAULT_V4_BIN,
    DEFAULT_WORKSPACE,
    LspClient,
    _completion_labels,
    _def_targets,
    _find_pos,
    _hover_text,
    _symbol_names,
    run_diff,
)


def _assert(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def _percentile(vals: list[float], pct: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int((len(s) * pct + 99) // 100) - 1))
    return s[idx]


def test_workspace_parity() -> None:
    ws = DEFAULT_WORKSPACE.resolve()
    app_p = ws / "app.mojo"
    geom_p = ws / "pkg" / "geometry.mojo"
    ext_p = ws / "pkg" / "extensions.mojo"
    ov_p = ws / "pkg" / "overloads.mojo"
    init_p = ws / "pkg" / "__init__.mojo"

    app_txt = app_p.read_text(encoding="utf-8")
    geom_txt = geom_p.read_text(encoding="utf-8")
    ext_txt = ext_p.read_text(encoding="utf-8")
    ov_txt = ov_p.read_text(encoding="utf-8")
    init_txt = init_p.read_text(encoding="utf-8")

    client = LspClient("mo-lsp", [str(DEFAULT_V4_BIN), "-I", str(ws)], os.environ.copy(), ws)
    try:
        init = client.initialize(ws.as_uri(), timeout=25.0)
        _assert("error" not in init and "_error" not in init, f"init failed: {init}")

        for p, t in [(init_p, init_txt), (geom_p, geom_txt), (ext_p, ext_txt), (ov_p, ov_txt), (app_p, app_txt)]:
            client.notify(
                "textDocument/didOpen",
                {"textDocument": {"uri": p.as_uri(), "languageId": "mojo", "version": 1, "text": t}},
            )

        sync = client.request("$/sync", {}, timeout=20.0)
        _assert("error" not in sync and sync.get("result", "bad") is None, f"$/sync must return null: {sync}")

        # 1. Hover: local var, qualified method NOT shadowed by bare top-level fn, overload, alias, generic struct.
        h_p = client.request("textDocument/hover", {"textDocument": {"uri": app_p.as_uri()}, "position": _find_pos(app_txt, "p.sum_coords()")})
        _assert("Point" in _hover_text(h_p), f"hover p expected Point, got {_hover_text(h_p)!r}")

        a_call = _find_pos(app_txt, "a.compute()")
        h_a_comp = client.request("textDocument/hover", {"textDocument": {"uri": app_p.as_uri()}, "position": {"line": a_call["line"], "character": a_call["character"] + 2}})
        h_a_comp_txt = _hover_text(h_a_comp)
        _assert(("self" in h_a_comp_txt) and ("compute" in h_a_comp_txt), f"hover a.compute bad: {h_a_comp_txt!r}")
        _assert("overloads.mojo" in h_a_comp_txt or "Alpha" in h_a_comp_txt, f"bare top-level compute() shadowed a.compute(): {h_a_comp_txt!r}")

        h_fmt_str = client.request("textDocument/hover", {"textDocument": {"uri": app_p.as_uri()}, "position": _find_pos(app_txt, 'fmt("hello")')})
        _assert("String" in _hover_text(h_fmt_str), f"hover fmt('hello') expected String overload, got {_hover_text(h_fmt_str)!r}")

        h_box = client.request("textDocument/hover", {"textDocument": {"uri": app_p.as_uri()}, "position": _find_pos(app_txt, "Box[Int]")})
        _assert("Box" in _hover_text(h_box), f"hover Box expected generic struct sig, got {_hover_text(h_box)!r}")

        h_ib = client.request("textDocument/hover", {"textDocument": {"uri": app_p.as_uri()}, "position": _find_pos(app_txt, "IntBox(")})
        _assert("IntBox" in _hover_text(h_ib), f"hover IntBox expected alias sig, got {_hover_text(h_ib)!r}")

        # 2. Definition: re-export, alias, qualified method vs bare top-level fn, overload.
        d_fmt = client.request("textDocument/definition", {"textDocument": {"uri": app_p.as_uri()}, "position": _find_pos(app_txt, 'fmt("hello")')})
        fmt_t = _def_targets(d_fmt)
        _assert(any(u.endswith("overloads.mojo") for u, _ in fmt_t), f"definition fmt('hello') -> {fmt_t}")

        d_a_comp = client.request("textDocument/definition", {"textDocument": {"uri": app_p.as_uri()}, "position": {"line": a_call["line"], "character": a_call["character"] + 2}})
        a_comp_t = _def_targets(d_a_comp)
        _assert(any(u.endswith("overloads.mojo") for u, _ in a_comp_t), f"definition a.compute() shadowed by app.compute: {a_comp_t}")

        top_c_line = _find_pos(app_txt, "top_c = compute()")
        d_top_comp = client.request("textDocument/definition", {"textDocument": {"uri": app_p.as_uri()}, "position": {"line": top_c_line["line"], "character": top_c_line["character"] + 8}})
        _assert(any(u.endswith("app.mojo") for u, _ in _def_targets(d_top_comp)), f"definition compute() -> {_def_targets(d_top_comp)}")

        # 3. typeDefinition: local `p: Point`, param `a: Alpha`, alias `ib: IntBox`.
        td_p = client.request("textDocument/typeDefinition", {"textDocument": {"uri": app_p.as_uri()}, "position": _find_pos(app_txt, "p.sum_coords()")})
        _assert(any(u.endswith("geometry.mojo") for u, _ in _def_targets(td_p)), f"typeDefinition p -> {_def_targets(td_p)}")

        td_ib = client.request("textDocument/typeDefinition", {"textDocument": {"uri": app_p.as_uri()}, "position": _find_pos(app_txt, "ib = IntBox")})
        _assert(any(u.endswith("geometry.mojo") for u, _ in _def_targets(td_ib)), f"typeDefinition ib -> {_def_targets(td_ib)}")

        # 4. implementation: trait Measurable -> Circle, Tagged, Badge (subtrait NamedMeasurable!).
        im_m = client.request("textDocument/implementation", {"textDocument": {"uri": geom_p.as_uri()}, "position": _find_pos(geom_txt, "Measurable:")})
        im_t = _def_targets(im_m)
        _assert(any(u.endswith("geometry.mojo") and ln == 22 for u, ln in im_t), f"expected Circle implementing Measurable: {im_t}")
        _assert(any(u.endswith("extensions.mojo") for u, _ in im_t), f"expected cross-file Tagged implementing Measurable: {im_t}")
        _assert(any(u.endswith("geometry.mojo") and ln == 30 for u, ln in im_t), f"expected Badge via subtrait NamedMeasurable: {im_t}")

        # 5. references & rename isolation: Alpha.compute MUST NOT hit Beta.compute or app.compute()!
        alpha_def = _find_pos(ov_txt, "def compute(self)")
        alpha_nm = {"line": alpha_def["line"], "character": alpha_def["character"] + 4}
        refs_ac = client.request(
            "textDocument/references",
            {"textDocument": {"uri": ov_p.as_uri()}, "position": alpha_nm, "context": {"includeDeclaration": True}},
        )
        ref_t = _def_targets(refs_ac)
        _assert(any(u.endswith("app.mojo") and ln == a_call["line"] for u, ln in ref_t), f"expected a.compute() in Alpha.compute refs: {ref_t}")
        b_call = _find_pos(app_txt, "b.compute()")
        _assert(not any(u.endswith("app.mojo") and ln == b_call["line"] for u, ln in ref_t), f"Beta.compute leaked into Alpha.compute refs: {ref_t}")

        ren_ac = client.request(
            "textDocument/rename",
            {"textDocument": {"uri": ov_p.as_uri()}, "position": alpha_nm, "newName": "alpha_calc"},
        )
        _assert("error" not in ren_ac and "changes" in (ren_ac.get("result") or {}), f"rename Alpha.compute failed: {ren_ac}")
        app_edits = []
        for k, v in ren_ac["result"]["changes"].items():
            if k.endswith("app.mojo"):
                app_edits.extend(v)
        _assert(any(e["range"]["start"]["line"] == a_call["line"] for e in app_edits), f"missing a.compute edit: {app_edits}")
        _assert(not any(e["range"]["start"]["line"] == b_call["line"] for e in app_edits), f"b.compute wrongly renamed: {app_edits}")

        # Shadowed local `val`: outer `var val = 1` MUST NOT touch inner `var val = 2`.
        outer_val = _find_pos(app_txt, "var val = 1")
        outer_nm = {"line": outer_val["line"], "character": outer_val["character"] + 4}
        inner_val = _find_pos(app_txt, "var val = 2")
        pr_val = client.request("textDocument/prepareRename", {"textDocument": {"uri": app_p.as_uri()}, "position": outer_nm})
        _assert((pr_val.get("result") or {}).get("placeholder") == "val", f"prepareRename val failed: {pr_val}")
        ren_val = client.request("textDocument/rename", {"textDocument": {"uri": app_p.as_uri()}, "position": outer_nm, "newName": "outer_v"})
        v_edits = [e for es in (ren_val.get("result") or {}).get("changes", {}).values() for e in es]
        _assert(not any(e["range"]["start"]["line"] == inner_val["line"] for e in v_edits), f"inner shadowed val leaked into outer rename: {v_edits}")
        _assert(len(v_edits) == 2, f"expected 2 outer val edits (decl + return), got {v_edits}")

        # B1: duplicate member name `Beta.value` MUST NOT hit `Alpha.value` or `Box.value`.
        beta_hdr = _find_pos(ov_txt, "struct Beta")
        beta_val = _find_pos(ov_txt, "var value: Int", start_line=beta_hdr["line"])
        beta_self_val = _find_pos(ov_txt, "self.value * 2")
        ren_bv = client.request(
            "textDocument/rename",
            {"textDocument": {"uri": ov_p.as_uri()}, "position": {"line": beta_val["line"], "character": beta_val["character"] + 4}, "newName": "beta_val"},
        )
        bv_edits = sorted(
            (Path(k.removeprefix("file://")).name, e["range"]["start"]["line"])
            for k, es in (ren_bv.get("result") or {}).get("changes", {}).items()
            for e in es
        )
        _assert(
            bv_edits == [("overloads.mojo", beta_val["line"]), ("overloads.mojo", beta_self_val["line"])],
            f"Beta.value rename leaked across structs: {bv_edits}",
        )

        # B2: parameter rename on `demo_features(a: Alpha, b: Beta)` must include `a.compute()`.
        demo_hdr = _find_pos(app_txt, "def demo_features(a: Alpha")
        ren_pa = client.request(
            "textDocument/rename",
            {"textDocument": {"uri": app_p.as_uri()}, "position": {"line": demo_hdr["line"], "character": demo_hdr["character"] + 18}, "newName": "alpha_arg"},
        )
        pa_edits = sorted(
            (Path(k.removeprefix("file://")).name, e["range"]["start"]["line"])
            for k, es in (ren_pa.get("result") or {}).get("changes", {}).items()
            for e in es
        )
        _assert(
            pa_edits == [("app.mojo", demo_hdr["line"]), ("app.mojo", a_call["line"])],
            f"demo_features param `a` rename wrong: {pa_edits}",
        )

        # B4: stdlib base_image MUST load even when cwd=workspace (hover Int != null, prepareRename Int/List == null).
        box_int_pos = _find_pos(app_txt, "Box[Int]")
        h_int = client.request(
            "textDocument/hover",
            {"textDocument": {"uri": app_p.as_uri()}, "position": {"line": box_int_pos["line"], "character": box_int_pos["character"] + 4}},
        )
        _assert("Int" in _hover_text(h_int), f"stdlib hover Int failed under cwd=ws: {h_int}")
        pr_int = client.request(
            "textDocument/prepareRename",
            {"textDocument": {"uri": app_p.as_uri()}, "position": {"line": box_int_pos["line"], "character": box_int_pos["character"] + 4}},
        )
        _assert(pr_int.get("result", "bad") is None, f"stdlib Int must NOT be renameable under cwd=ws: {pr_int}")

        # 6. completion: `p.` includes `sum_coords`
        p_call = _find_pos(app_txt, "p.sum_coords()")
        comp = client.request("textDocument/completion", {"textDocument": {"uri": app_p.as_uri()}, "position": {"line": p_call["line"], "character": p_call["character"] + 2}})
        _assert("sum_coords" in _completion_labels(comp), f"missing sum_coords in completion: {sorted(_completion_labels(comp))[:20]}")

        # 7. signatureHelp: 2-arg call selects 2-arg overload
        # Use direct call in a temp doc:
        sig_doc_txt = (
            "def pick(x: Int) -> Int:\n"
            "    return x\n"
            "def pick(x: String) -> String:\n"
            "    return x\n"
            "def pick(x: Int, label: String) -> String:\n"
            "    return label\n"
            "def caller():\n"
            '    _ = pick(1, "hi")\n'
        )
        with tempfile.TemporaryDirectory() as td:
            sp = Path(td) / "sig_test.mojo"
            sp.write_text(sig_doc_txt, encoding="utf-8")
            client.notify("textDocument/didOpen", {"textDocument": {"uri": sp.as_uri(), "languageId": "mojo", "version": 1, "text": sig_doc_txt}})
            client.request("$/sync", {}, timeout=15.0)
            sh = client.request("textDocument/signatureHelp", {"textDocument": {"uri": sp.as_uri()}, "position": _find_pos(sig_doc_txt, '"hi"')})
            sh_res = sh.get("result") or {}
            sigs = sh_res.get("signatures") or []
            _assert(len(sigs) == 3, f"expected 3 pick overloads, got {sigs}")
            act = sh_res.get("activeSignature", -1)
            _assert("label" in sigs[act]["label"], f"expected 2-arg overload selected, got act={act} {sigs[act]}")

            # 8. inlayHint
            ih = client.request("textDocument/inlayHint", {"textDocument": {"uri": app_p.as_uri()}, "range": {"start": {"line": 0, "character": 0}, "end": {"line": len(app_txt.splitlines()), "character": 0}}})
            _assert(isinstance(ih.get("result"), list) and len(ih["result"]) >= 1, f"expected inlay hints, got {ih}")

            # 9. documentSymbol
            ds = client.request("textDocument/documentSymbol", {"textDocument": {"uri": app_p.as_uri()}})
            _assert("demo_features" in _symbol_names(ds) and "compute" in _symbol_names(ds), f"missing doc symbols: {_symbol_names(ds)}")

            # 10. codeAction (match exhaustiveness quickfix)
            match_txt = (
                "enum Light:\n"
                "    case Red\n"
                "    case Yellow\n"
                "    case Green\n"
                "def step(l: Light) -> Int:\n"
                "    match l:\n"
                "        case .Red:\n"
                "            return 1\n"
            )
            mp = Path(td) / "match_fix.mojo"
            mp.write_text(match_txt, encoding="utf-8")
            client.notify("textDocument/didOpen", {"textDocument": {"uri": mp.as_uri(), "languageId": "mojo", "version": 1, "text": match_txt}})
            client.request("$/sync", {}, timeout=15.0)
            ca = client.request(
                "textDocument/codeAction",
                {
                    "textDocument": {"uri": mp.as_uri()},
                    "range": {"start": {"line": 5, "character": 4}, "end": {"line": 7, "character": 20}},
                    "context": {"diagnostics": []},
                },
            )
            acts = ca.get("result") or []
            _assert(isinstance(acts, list) and len(acts) >= 1, f"expected match quickfix codeAction, got {ca}")
            _assert(any("Yellow" in str(a) or "missing" in str(a).lower() or "exhaustive" in str(a).lower() or "case" in str(a).lower() for a in acts), f"unexpected codeActions: {acts}")

            # B1 (`documentSymbol`): duplicate `val` field under Alpha and Beta must report distinct lines.
            dup_txt = (
                "struct Alpha:\n"
                "    var val: Int\n"
                "\n"
                "struct Beta:\n"
                "    var val: Int\n"
            )
            dp = Path(td) / "dup_sym.mojo"
            dp.write_text(dup_txt, encoding="utf-8")
            client.notify("textDocument/didOpen", {"textDocument": {"uri": dp.as_uri(), "languageId": "mojo", "version": 1, "text": dup_txt}})
            client.request("$/sync", {}, timeout=15.0)
            ds_dup = client.request("textDocument/documentSymbol", {"textDocument": {"uri": dp.as_uri()}})
            syms_dup = ds_dup.get("result") or []
            _assert(len(syms_dup) == 2, f"expected 2 structs in dup_sym, got {syms_dup}")
            a_val_ln = syms_dup[0]["children"][0]["selectionRange"]["start"]["line"]
            b_val_ln = syms_dup[1]["children"][0]["selectionRange"]["start"]["line"]
            _assert(a_val_ln == 1 and b_val_ln == 4, f"Beta.val documentSymbol line wrong: Alpha={a_val_ln} Beta={b_val_ln}")

            # B2 (nested param rename) + B3 (local shadowing top-level `def value()`).
            scope_txt = (
                "def value() -> Int:\n"
                "    return 0\n"
                "def other_fn(x: Int) -> Int:\n"
                "    return x\n"
                "def test_scopes(x: Int) -> Int:\n"
                "    var value = 1\n"
                "    def inner(x: Int) -> Int:\n"
                "        return x + 5\n"
                "    return x + value + inner(x)\n"
            )
            scp = Path(td) / "scope_test.mojo"
            scp.write_text(scope_txt, encoding="utf-8")
            client.notify("textDocument/didOpen", {"textDocument": {"uri": scp.as_uri(), "languageId": "mojo", "version": 1, "text": scope_txt}})
            client.request("$/sync", {}, timeout=15.0)
            ren_ox = client.request("textDocument/rename", {"textDocument": {"uri": scp.as_uri()}, "position": {"line": 4, "character": 16}, "newName": "outer_x"})
            ox_lines = sorted(e["range"]["start"]["line"] for es in (ren_ox.get("result") or {}).get("changes", {}).values() for e in es)
            _assert(ox_lines == [4, 8, 8], f"outer param x rename wrong: {ox_lines}")
            ren_ix = client.request("textDocument/rename", {"textDocument": {"uri": scp.as_uri()}, "position": {"line": 6, "character": 14}, "newName": "inner_x"})
            ix_lines = sorted(e["range"]["start"]["line"] for es in (ren_ix.get("result") or {}).get("changes", {}).values() for e in es)
            _assert(ix_lines == [6, 7], f"nested param x rename wrong: {ix_lines}")
            ren_lv = client.request("textDocument/rename", {"textDocument": {"uri": scp.as_uri()}, "position": {"line": 5, "character": 8}, "newName": "local_v"})
            lv_edits = sorted(
                (Path(k.removeprefix("file://")).name, e["range"]["start"]["line"])
                for k, es in (ren_lv.get("result") or {}).get("changes", {}).items()
                for e in es
            )
            _assert(lv_edits == [("scope_test.mojo", 5), ("scope_test.mojo", 8)], f"local value shadow rename wrong: {lv_edits}")

            # R1 / W2-B1 & NB-1: multi-line def body->param, struct method body var/param,
            # multi-line local-shadows-toplevel, trailing-`)` param line, and def value() vs struct S: var value.
            ml_txt = (
                "def top_c() -> Int:\n"
                "    return 99\n"
                "def nb1_val() -> Int:\n"
                "    return 0\n"
                "struct S:\n"
                "    var nb1_val: Int\n"
                "def ml_a(\n"
                "    x: Int,\n"
                "    y: Int, # (comment: ,\n"
                ") -> Int:\n"
                "    var tmp = x + 1\n"
                "    var top_c = y\n"
                "    return tmp + top_c\n"
                "def ml_b(\n"
                "    x: Int,\n"
                "    elem_e: Int, default_mode: Int) -> Int:\n"
                "    var tmp = x + elem_e\n"
                "    return tmp\n"
                "struct BoxML:\n"
                "    var base: Int\n"
                "    def m1(\n"
                "        self,\n"
                "        x: Int,\n"
                "    ) -> Int:\n"
                "        var tmp = self.base + x\n"
                "        return tmp\n"
                "    def m2(\n"
                "        self,\n"
                "        x: Int,\n"
                "    ) -> Int:\n"
                "        var tmp = self.base - x\n"
                "        return tmp\n"
            )
            mlp = Path(td) / "ml_scope.mojo"
            mlp.write_text(ml_txt, encoding="utf-8")
            client.notify("textDocument/didOpen", {"textDocument": {"uri": mlp.as_uri(), "languageId": "mojo", "version": 1, "text": ml_txt}})
            client.request("$/sync", {}, timeout=15.0)

            def _edit_lines(resp: dict) -> list[int]:
                return sorted(
                    e["range"]["start"]["line"]
                    for es in (resp.get("result") or {}).get("changes", {}).values()
                    for e in es
                )

            def _ref_lines(resp: dict) -> list[int]:
                return sorted(ln for _, ln in _def_targets(resp))

            mla_x_use = _find_pos(ml_txt, "var tmp = x + 1")
            mla_x_pos = {"line": mla_x_use["line"], "character": mla_x_use["character"] + 10}
            _assert(_ref_lines(client.request("textDocument/references", {"textDocument": {"uri": mlp.as_uri()}, "position": mla_x_pos, "context": {"includeDeclaration": True}})) == [7, 10], "ml_a param x refs wrong")
            _assert(_edit_lines(client.request("textDocument/rename", {"textDocument": {"uri": mlp.as_uri()}, "position": mla_x_pos, "newName": "xa"})) == [7, 10], "ml_a param x rename wrong")

            mla_tmp_pos = {"line": mla_x_use["line"], "character": mla_x_use["character"] + 4}
            _assert(_edit_lines(client.request("textDocument/rename", {"textDocument": {"uri": mlp.as_uri()}, "position": mla_tmp_pos, "newName": "ta"})) == [10, 12], "ml_a local tmp rename wrong")

            mlb_el_use = _find_pos(ml_txt, "var tmp = x + elem_e")
            mlb_el_pos = {"line": mlb_el_use["line"], "character": mlb_el_use["character"] + 14}
            _assert(_edit_lines(client.request("textDocument/rename", {"textDocument": {"uri": mlp.as_uri()}, "position": mlb_el_pos, "newName": "el"})) == [15, 16], "ml_b trailing-`)` elem_e rename wrong")

            m1_tmp_use = _find_pos(ml_txt, "var tmp = self.base + x")
            m1_x_pos = {"line": m1_tmp_use["line"], "character": m1_tmp_use["character"] + 22}
            m1_tmp_pos = {"line": m1_tmp_use["line"], "character": m1_tmp_use["character"] + 4}
            _assert(_edit_lines(client.request("textDocument/rename", {"textDocument": {"uri": mlp.as_uri()}, "position": m1_x_pos, "newName": "xm1"})) == [22, 24], "BoxML.m1 param x rename wrong")
            _assert(_edit_lines(client.request("textDocument/rename", {"textDocument": {"uri": mlp.as_uri()}, "position": m1_tmp_pos, "newName": "tm1"})) == [24, 25], "BoxML.m1 local tmp rename wrong")

            ml_tc = _find_pos(ml_txt, "var top_c = y")
            _assert(_edit_lines(client.request("textDocument/rename", {"textDocument": {"uri": mlp.as_uri()}, "position": {"line": ml_tc["line"], "character": ml_tc["character"] + 4}, "newName": "ltc"})) == [11, 12], "multi-line local top_c leaked into top-level def top_c()")

            top_val = _find_pos(ml_txt, "def nb1_val() -> Int:")
            tv_edits = _edit_lines(client.request("textDocument/rename", {"textDocument": {"uri": mlp.as_uri()}, "position": {"line": top_val["line"], "character": top_val["character"] + 4}, "newName": "top_v"}))
            _assert(tv_edits == [2], f"top-level def nb1_val() leaked into struct S.nb1_val: {tv_edits}")

        print("[PASS] test_workspace_parity (all 10 feature families + $/sync + B1-B4 + R1/NB-1 isolation)")
    finally:
        client.shutdown()


def test_diff_harness() -> None:
    report = run_diff(DEFAULT_V4_BIN, DEFAULT_UPSTREAM_BIN, DEFAULT_WORKSPACE)
    c = report["counts"]
    _assert(c["V4_FAIL"] == 0, f"lsp_diff reported V4_FAIL={c['V4_FAIL']}: {report['results']}")
    _assert(c["DIVERGE"] == 0, f"lsp_diff reported DIVERGE={c['DIVERGE']}: {report['results']}")
    _assert(c["MATCH"] >= 13, f"expected >=13 MATCH vs upstream, got {c}: {report['results']}")
    print(f"[PASS] test_diff_harness (MATCH={c['MATCH']} UNSUPPORTED_UPSTREAM={c['UNSUPPORTED_UPSTREAM']} DIVERGE={c['DIVERGE']} V4_FAIL={c['V4_FAIL']})")


def test_live_burst_latency() -> None:
    target = REPO_ROOT / "src" / "mo_v4" / "sema_expr" / "check_body.mojo"
    text = target.read_text(encoding="utf-8")
    uri = target.as_uri()
    # Pick a line near the middle with code
    lines = text.splitlines()
    mid = min(len(lines) - 2, max(10, len(lines) // 3))
    client = LspClient(
        "mo-lsp",
        [
            str(DEFAULT_V4_BIN),
            "-I",
            str(REPO_ROOT / "src"),
            "-I",
            str(REPO_ROOT / "third_party" / "perno"),
        ],
        os.environ.copy(),
        REPO_ROOT,
    )
    try:
        client.initialize(REPO_ROOT.as_uri(), timeout=25.0)
        client.notify("textDocument/didOpen", {"textDocument": {"uri": uri, "languageId": "mojo", "version": 1, "text": text}})
        client.request("$/sync", {}, timeout=30.0)

        lat_comp: list[float] = []
        lat_dot: list[float] = []
        lat_hov: list[float] = []
        lat_sh: list[float] = []
        lat_ih: list[float] = []
        dot_needle = "rv = self.body.ir.get_op_result(op_id, 0)"
        dot_matches = [i for i, ln in enumerate(lines) if dot_needle in ln]
        _assert(
            len(dot_matches) == 1,
            f"expected unique match for {dot_needle!r} in {target.name}, got {dot_matches}",
        )
        dot_line = dot_matches[0]
        _assert(dot_line > mid, f"expected dot_line ({dot_line}) > mid ({mid}) in {target.name}")
        dot_prefix = "self.body.ir."
        dot_pos = lines[dot_line].find(dot_prefix)
        _assert(dot_pos >= 0, f"missing {dot_prefix!r} on line {dot_line + 1} of {target.name}")
        dot_col = dot_pos + len(dot_prefix)
        for step in range(2, 22):
            if step % 3 == 0:
                change = {"range": {"start": {"line": mid, "character": 0}, "end": {"line": mid, "character": 0}}, "text": "def _bad(((\n"}
                qline = mid + 1
                dline = dot_line + 1
            elif step % 3 == 1:
                change = {"range": {"start": {"line": mid, "character": 0}, "end": {"line": mid + 1, "character": 0}}, "text": ""}
                qline = mid
                dline = dot_line
            else:
                change = {"range": {"start": {"line": mid, "character": 0}, "end": {"line": mid, "character": 0}}, "text": " "}
                qline = mid
                dline = dot_line
            client.notify(
                "textDocument/didChange",
                {"textDocument": {"uri": uri, "version": step}, "contentChanges": [change]},
            )
            # Drain the edit with a lightweight hover before timing pure queries
            # so `def _bad(((\n` full-reparse time is reported separately from query time.
            t_hov0 = time.perf_counter_ns()
            r2 = client.request("textDocument/hover", {"textDocument": {"uri": uri}, "position": {"line": qline, "character": 1}}, timeout=5.0)
            lat_hov.append((time.perf_counter_ns() - t_hov0) / 1e6)
            _assert("error" not in r2 and "_error" not in r2, f"hover failed: {r2}")

            t0 = time.perf_counter_ns()
            r1 = client.request("textDocument/completion", {"textDocument": {"uri": uri}, "position": {"line": qline, "character": 1}}, timeout=5.0)
            lat_comp.append((time.perf_counter_ns() - t0) / 1e6)
            _assert("error" not in r1 and "_error" not in r1, f"completion failed: {r1}")

            t0 = time.perf_counter_ns()
            rd = client.request("textDocument/completion", {"textDocument": {"uri": uri}, "position": {"line": dline, "character": dot_col}}, timeout=5.0)
            lat_dot.append((time.perf_counter_ns() - t0) / 1e6)
            _assert("error" not in rd and "_error" not in rd, f"dot completion failed: {rd}")

            t0 = time.perf_counter_ns()
            r3 = client.request("textDocument/signatureHelp", {"textDocument": {"uri": uri}, "position": {"line": qline, "character": 1}}, timeout=5.0)
            lat_sh.append((time.perf_counter_ns() - t0) / 1e6)
            _assert("error" not in r3 and "_error" not in r3, f"signatureHelp failed: {r3}")

            t0 = time.perf_counter_ns()
            r4 = client.request(
                "textDocument/inlayHint",
                {
                    "textDocument": {"uri": uri},
                    "range": {"start": {"line": max(0, dline - 30), "character": 0}, "end": {"line": dline + 30, "character": 0}},
                },
                timeout=5.0,
            )
            lat_ih.append((time.perf_counter_ns() - t0) / 1e6)
            _assert("error" not in r4 and "_error" not in r4, f"inlayHint failed: {r4}")

        all_q = lat_comp + lat_dot + lat_sh + lat_ih
        opt_file = DEFAULT_V4_BIN.parent / f".{DEFAULT_V4_BIN.name}.opt"
        opt_label = (opt_file.read_text(encoding="utf-8", errors="replace").strip() or "unknown") if opt_file.is_file() else "unknown"
        print(
            f"[PASS] test_live_burst_latency ({target.name}, {len(lines)} LOC, {opt_label}): "
            f"comp p50={_percentile(lat_comp, 50):.2f}ms p99={_percentile(lat_comp, 99):.2f}ms | "
            f"dot p50={_percentile(lat_dot, 50):.2f}ms p99={_percentile(lat_dot, 99):.2f}ms | "
            f"hov+edit p50={_percentile(lat_hov, 50):.2f}ms p99={_percentile(lat_hov, 99):.2f}ms | "
            f"sig p50={_percentile(lat_sh, 50):.2f}ms p99={_percentile(lat_sh, 99):.2f}ms | "
            f"ih60L p50={_percentile(lat_ih, 50):.2f}ms p99={_percentile(lat_ih, 99):.2f}ms | "
            f"queries p50={_percentile(all_q, 50):.2f}ms p99={_percentile(all_q, 99):.2f}ms"
        )
    finally:
        client.shutdown()


def test_did_change_trivia_shift_parity() -> None:
    """Verify push + pull diagnostics match batch after trivia-only didChange shifts (F3)."""
    checker_bin = REPO_ROOT / "bin" / "mo-check"
    _assert(checker_bin.is_file(), f"missing checker binary: {checker_bin}")

    def _batch_norm(path: Path) -> list[tuple[int, int, str, str]]:
        proc = subprocess.run(
            [str(checker_bin), "--output-format", "json", str(path)],
            capture_output=True,
            text=True,
            timeout=30,
        )
        raw = json.loads(proc.stdout)
        diags = raw.get("diagnostics", raw) if isinstance(raw, dict) else raw
        out = []
        for d in diags:
            sev = str(d.get("severity", "")).lower()
            sp = d.get("span") or {}
            out.append((int(sp.get("line", 0)), int(sp.get("col", 0)), sev, str(d.get("message", ""))))
        return sorted(out)

    def _lsp_norm(items: list[dict]) -> list[tuple[int, int, str, str]]:
        sev_map = {1: "error", 2: "warning", 3: "info", 4: "hint"}
        out = []
        for d in items:
            st = (d.get("range") or {}).get("start") or {}
            sev = sev_map.get(int(d.get("severity", 0)), str(d.get("severity", "")).lower())
            out.append((int(st.get("line", 0)) + 1, int(st.get("character", 0)) + 1, sev, str(d.get("message", ""))))
        return sorted(out)

    def _check_case(
        client: LspClient,
        td_path: Path,
        name: str,
        versions: list[tuple[str, list[dict] | None]],
    ) -> None:
        fp = td_path / f"{name}.mojo"
        uri = fp.as_uri()
        prev_rid = None
        for idx, (text, ranged_changes) in enumerate(versions, start=1):
            fp.write_text(text, encoding="utf-8", newline="")
            client.diagnostics.pop(uri, None)
            if idx == 1:
                client.notify(
                    "textDocument/didOpen",
                    {"textDocument": {"uri": uri, "languageId": "mojo", "version": idx, "text": text}},
                )
            else:
                changes = ranged_changes if ranged_changes is not None else [{"text": text}]
                client.notify(
                    "textDocument/didChange",
                    {"textDocument": {"uri": uri, "version": idx}, "contentChanges": changes},
                )
            sync = client.request("$/sync", {}, timeout=15.0)
            _assert("error" not in sync, f"{name} v{idx} $/sync failed: {sync}")
            push_items = client.diagnostics.get(uri, [])
            pull_params: dict = {"textDocument": {"uri": uri}}
            if prev_rid is not None:
                pull_params["previousResultId"] = prev_rid
            pull = client.request("textDocument/diagnostic", pull_params, timeout=15.0)
            pull_res = pull.get("result") or {}
            _assert(pull_res.get("kind") == "full", f"{name} v{idx} expected full pull diag, got {pull_res}")
            prev_rid = pull_res.get("resultId")
            pull_items = list(pull_res.get("items") or [])
            bat = _batch_norm(fp)
            push_n = _lsp_norm(push_items)
            pull_n = _lsp_norm(pull_items)
            _assert(push_n == bat, f"{name} v{idx} push != batch:\n  push={push_n}\n  batch={bat}")
            _assert(pull_n == bat, f"{name} v{idx} pull != batch:\n  pull={pull_n}\n  batch={bat}")

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        client = LspClient("mo-lsp", [str(DEFAULT_V4_BIN)], os.environ.copy(), td_path)
        try:
            init = client.initialize(td_path.as_uri(), timeout=25.0)
            _assert("error" not in init and "_error" not in init, f"init failed: {init}")

            bt_v1 = "def f():\n    pass\n    var x = `bad2\n"
            bt_v2 = "# c1\n" + bt_v1
            bt_v3 = ("# café\r\n" + bt_v1).replace("\n", "\r\n").replace("\r\r\n", "\r\n")
            bt_v4 = "# a\n# b\n# c\n" + bt_v1
            _check_case(client, td_path, "backtick_shift", [(bt_v1, None), (bt_v2, None), (bt_v3, None), (bt_v4, None), (bt_v1, None)])

            ranged_v1 = "def f():\n    var x = `oops\n"
            ranged_v2 = ("\n" * 5) + ranged_v1
            _check_case(
                client,
                td_path,
                "backtick_ranged",
                [
                    (ranged_v1, None),
                    (ranged_v2, [{"range": {"start": {"line": 0, "character": 0}, "end": {"line": 0, "character": 0}}, "text": "\n" * 5}]),
                    (ranged_v1, [{"range": {"start": {"line": 0, "character": 0}, "end": {"line": 5, "character": 0}}, "text": ""}]),
                ],
            )

            imp_v1 = "from no_such_x import y\n"
            imp_v2 = ("\n" * 5) + imp_v1
            imp_v3 = "# c1\n# c2\n" + imp_v1
            _check_case(client, td_path, "import_shift", [(imp_v1, None), (imp_v2, None), (imp_v3, None), (imp_v1, None)])

            sem_v1 = "def f():\n    return unknown_var_xyz\n"
            sem_v2 = "# top\n" + sem_v1
            _check_case(client, td_path, "sem_shift", [(sem_v1, None), (sem_v2, None), (sem_v1, None)])

            str_v1 = 'def f():\n    var s = "unterm\n'
            str_v2 = "# top\n" + str_v1
            _check_case(client, td_path, "str_shift", [(str_v1, None), (str_v2, None), (str_v1, None)])

            two_v1 = "def f():\n    return unknown_a\n\ndef g():\n    return unknown_b\n"
            two_v2 = "def f():\n    return unknown_a\n# between\n\ndef g():\n    return unknown_b\n"
            two_v3 = "# c1\n# c2\n" + two_v2
            _check_case(client, td_path, "between_errors", [(two_v1, None), (two_v2, None), (two_v3, None), (two_v1, None)])

            inbody_v1 = "def f():\n    # top\n    return unknown_in\n    # bot\n"
            inbody_v2 = "def f():\n    # top\n    # extra\n    return unknown_in\n"
            inbody_v3 = "def f():\n    # top\n    # extra\n    # extra2\n    return unknown_in\n"
            _check_case(client, td_path, "in_body_trivia", [(inbody_v1, None), (inbody_v2, None), (inbody_v3, None), (inbody_v1, None)])
        finally:
            client.shutdown()
    print("[PASS] test_did_change_trivia_shift_parity (F3 push+pull vs batch)")


def test_did_change_horizontal_ws_parity() -> None:
    """Verify push + pull start/end UTF-16 ranges match batch after mid-line whitespace edits (F3-H)."""
    checker_bin = REPO_ROOT / "bin" / "mo-check"
    _assert(checker_bin.is_file(), f"missing checker binary: {checker_bin}")

    def _byte_to_utf16_pos(raw: bytes, byte_off: int) -> tuple[int, int]:
        clamped = max(0, min(byte_off, len(raw)))
        line = 0
        line_start = 0
        i = 0
        while i < clamped:
            b = raw[i]
            if b == 13:  # '\r'
                if i + 1 < clamped and raw[i + 1] == 10:
                    i += 1
                line += 1
                line_start = i + 1
            elif b == 10:  # '\n'
                line += 1
                line_start = i + 1
            i += 1
        prefix_u16 = len(raw[line_start:clamped].decode("utf-8").encode("utf-16-le")) // 2
        return (line, prefix_u16)

    def _batch_norm_range(path: Path, text: str) -> list[tuple[int, int, int, int, str, str]]:
        raw_bytes = text.encode("utf-8")
        proc = subprocess.run(
            [str(checker_bin), "--output-format", "json", str(path)],
            capture_output=True,
            text=True,
            timeout=30,
        )
        raw = json.loads(proc.stdout)
        diags = raw.get("diagnostics", raw) if isinstance(raw, dict) else raw
        out = []
        for d in diags:
            sev = str(d.get("severity", "")).lower()
            sp = d.get("span") or {}
            sb = int(sp.get("start_byte", 0))
            eb = int(sp.get("end_byte", sb))
            if eb > sb:
                sl, sc = _byte_to_utf16_pos(raw_bytes, sb)
                el, ec = _byte_to_utf16_pos(raw_bytes, eb)
            else:
                sl = max(0, int(sp.get("line", 1)) - 1)
                sc = max(0, int(sp.get("col", 1)) - 1)
                el, ec = sl, sc
            out.append((sl, sc, el, ec, sev, str(d.get("message", ""))))
        return sorted(out)

    def _lsp_norm_range(items: list[dict]) -> list[tuple[int, int, int, int, str, str]]:
        sev_map = {1: "error", 2: "warning", 3: "info", 4: "hint"}
        out = []
        for d in items:
            rng = d.get("range") or {}
            st = rng.get("start") or {}
            en = rng.get("end") or {}
            sev = sev_map.get(int(d.get("severity", 0)), str(d.get("severity", "")).lower())
            out.append(
                (
                    int(st.get("line", 0)),
                    int(st.get("character", 0)),
                    int(en.get("line", 0)),
                    int(en.get("character", 0)),
                    sev,
                    str(d.get("message", "")),
                )
            )
        return sorted(out)

    def _check_case(
        client: LspClient,
        td_path: Path,
        name: str,
        versions: list[tuple[str, list[dict] | None]],
    ) -> None:
        fp = td_path / f"{name}.mojo"
        uri = fp.as_uri()
        prev_rid = None
        for idx, (text, ranged_changes) in enumerate(versions, start=1):
            fp.write_text(text, encoding="utf-8", newline="")
            client.diagnostics.pop(uri, None)
            if idx == 1:
                client.notify(
                    "textDocument/didOpen",
                    {"textDocument": {"uri": uri, "languageId": "mojo", "version": idx, "text": text}},
                )
            else:
                changes = ranged_changes if ranged_changes is not None else [{"text": text}]
                client.notify(
                    "textDocument/didChange",
                    {"textDocument": {"uri": uri, "version": idx}, "contentChanges": changes},
                )
            sync = client.request("$/sync", {}, timeout=15.0)
            _assert("error" not in sync, f"{name} v{idx} $/sync failed: {sync}")
            push_items = client.diagnostics.get(uri, [])
            pull_params: dict = {"textDocument": {"uri": uri}}
            if prev_rid is not None:
                pull_params["previousResultId"] = prev_rid
            pull = client.request("textDocument/diagnostic", pull_params, timeout=15.0)
            pull_res = pull.get("result") or {}
            _assert(pull_res.get("kind") == "full", f"{name} v{idx} expected full pull diag, got {pull_res}")
            prev_rid = pull_res.get("resultId")
            pull_items = list(pull_res.get("items") or [])
            bat = _batch_norm_range(fp, text)
            push_n = _lsp_norm_range(push_items)
            pull_n = _lsp_norm_range(pull_items)
            _assert(push_n == bat, f"{name} v{idx} push range != batch:\n  push={push_n}\n  batch={bat}")
            _assert(pull_n == bat, f"{name} v{idx} pull range != batch:\n  pull={pull_n}\n  batch={bat}")

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        client = LspClient("mo-lsp", [str(DEFAULT_V4_BIN)], os.environ.copy(), td_path)
        try:
            init = client.initialize(td_path.as_uri(), timeout=25.0)
            _assert("error" not in init and "_error" not in init, f"init failed: {init}")

            _check_case(
                client,
                td_path,
                "ws_return_roundtrip",
                [
                    ("def f() -> Int:\n    return unknown_var_xyz\n", None),
                    ("def f() -> Int:\n    return    unknown_var_xyz\n", None),
                    ("def f() -> Int:\n    return unknown_var_xyz\n", None),
                ],
            )
            _check_case(
                client,
                td_path,
                "ws_double_tab",
                [
                    ("def f() -> Int:\n    return unknown_tab\n", None),
                    ("def f() -> Int:\n    return\t\tunknown_tab\n", None),
                    ("def f() -> Int:\n    return unknown_tab\n", None),
                ],
            )
            _check_case(
                client,
                td_path,
                "ws_utf8_shift",
                [
                    ('def f() -> String:\n    return "café" +   unknown_utf8\n', None),
                    ('def f() -> String:\n    return "café" +       unknown_utf8\n', None),
                    ('def f() -> String:\n    return "café" +   unknown_utf8\n', None),
                ],
            )
            _check_case(
                client,
                td_path,
                "ws_two_errs",
                [
                    ("def f() -> Int:\n    var a = unknown_1 + unknown_2\n    return a\n", None),
                    ("def f() -> Int:\n    var a =    unknown_1 + unknown_2\n    return a\n", None),
                    ("def f() -> Int:\n    var a = unknown_1 + unknown_2\n    return a\n", None),
                ],
            )
            _check_case(
                client,
                td_path,
                "ws_struct_method",
                [
                    ("struct S:\n    def m1(self) -> Int:\n        return unknown_s\n", None),
                    ("struct S:\n    def m1(self) -> Int:\n        return     unknown_s\n", None),
                    ("struct S:\n    def m1(self) -> Int:\n        return unknown_s\n", None),
                ],
            )
            _check_case(
                client,
                td_path,
                "ws_ranged_insert",
                [
                    ("def f() -> Int:\n    var x = unknown_one\n    return x\n", None),
                    (
                        "def f() -> Int:\n    var x =     unknown_one\n    return x\n",
                        [{"range": {"start": {"line": 1, "character": 12}, "end": {"line": 1, "character": 12}}, "text": "    "}],
                    ),
                    (
                        "def f() -> Int:\n    var x = unknown_one\n    return x\n",
                        [{"range": {"start": {"line": 1, "character": 12}, "end": {"line": 1, "character": 16}}, "text": ""}],
                    ),
                ],
            )
            _check_case(
                client,
                td_path,
                "ws_semicolon",
                [
                    ("def f() -> Int:\n    var a = 1; var b = unknown_semi\n    return a + b\n", None),
                    ("def f() -> Int:\n    var a = 1;     var b = unknown_semi\n    return a + b\n", None),
                ],
            )
            _check_case(
                client,
                td_path,
                "ws_trailing_comment",
                [
                    ("def f() -> Int:\n    return unknown_x\n", None),
                    ("def f() -> Int:\n    return   unknown_x  # trailing\n", None),
                    ("def f() -> Int:\n    return   unknown_x  # trailing 2\n", None),
                ],
            )
        finally:
            client.shutdown()
    print("[PASS] test_did_change_horizontal_ws_parity (F3-H push+pull start/end ranges vs batch)")


def test_wave4_cancel_notebook_and_ws_symbols() -> None:
    with tempfile.TemporaryDirectory(prefix="mo_lsp_w4_") as td:
        td_path = Path(td)
        # 1. Closed-file workspace/symbol (never opened via didOpen)
        closed_file = td_path / "hidden_mod.mojo"
        closed_file.write_text(
            "struct Wave4ClosedWidget:\n    var val: Int\n", encoding="utf-8"
        )
        client = LspClient(
            "mo-lsp",
            [
                str(DEFAULT_V4_BIN),
                "--disable-prebuilt-packages",
                "--max-workspace-files",
                "64",
                "-I",
                str(td_path),
            ],
            os.environ.copy(),
            td_path,
        )
        try:
            init = client.initialize(td_path.as_uri(), timeout=15.0)
            _assert("error" not in init, f"init failed: {init}")
            ws_resp = client.request(
                "workspace/symbol", {"query": "Wave4ClosedWidget"}, timeout=15.0
            )
            names = _symbol_names(ws_resp)
            _assert(
                "Wave4ClosedWidget" in names,
                f"expected closed-file symbol Wave4ClosedWidget in {names}",
            )
            # Invalidate closed-file cache via didChangeWatchedFiles (type 2)
            closed_file.write_text(
                "struct Wave4RenamedWidget:\n    var val: Int\n", encoding="utf-8"
            )
            client.notify(
                "workspace/didChangeWatchedFiles",
                {"changes": [{"uri": closed_file.as_uri(), "type": 2}]},
            )
            ws_after_watch = client.request(
                "workspace/symbol", {"query": "Wave4RenamedWidget"}, timeout=15.0
            )
            _assert(
                "Wave4RenamedWidget" in _symbol_names(ws_after_watch),
                f"expected Wave4RenamedWidget after watched change, got {ws_after_watch}",
            )
            ws_old = client.request(
                "workspace/symbol", {"query": "Wave4ClosedWidget"}, timeout=15.0
            )
            _assert(
                "Wave4ClosedWidget" not in _symbol_names(ws_old),
                f"stale Wave4ClosedWidget should be evicted, got {ws_old}",
            )
            # Open + unsaved edit wins; didClose invalidates and reverts to disk
            client.notify(
                "textDocument/didOpen",
                {
                    "textDocument": {
                        "uri": closed_file.as_uri(),
                        "languageId": "mojo",
                        "version": 1,
                        "text": "struct Wave4UnsavedWidget:\n    var val: Int\n",
                    }
                },
            )
            ws_open = client.request(
                "workspace/symbol", {"query": "Wave4UnsavedWidget"}, timeout=15.0
            )
            _assert(
                "Wave4UnsavedWidget" in _symbol_names(ws_open),
                f"expected open Wave4UnsavedWidget, got {ws_open}",
            )
            client.notify(
                "textDocument/didClose",
                {"textDocument": {"uri": closed_file.as_uri()}},
            )
            ws_closed = client.request(
                "workspace/symbol", {"query": "Wave4UnsavedWidget"}, timeout=15.0
            )
            _assert(
                "Wave4UnsavedWidget" not in _symbol_names(ws_closed),
                f"expected Wave4UnsavedWidget cleared after didClose, got {ws_closed}",
            )
            ws_disk = client.request(
                "workspace/symbol", {"query": "Wave4RenamedWidget"}, timeout=15.0
            )
            _assert(
                "Wave4RenamedWidget" in _symbol_names(ws_disk),
                f"expected disk Wave4RenamedWidget after didClose, got {ws_disk}",
            )

            # 2. Notebook round-trip over stdio
            nb_uri = (td_path / "demo.ipynb").as_uri()
            c0 = f"vscode-notebook-cell:{(td_path / 'demo.ipynb').as_posix()}#c0"
            c1 = f"vscode-notebook-cell:{(td_path / 'demo.ipynb').as_posix()}#c1"
            client.notify(
                "notebookDocument/didOpen",
                {
                    "notebookDocument": {
                        "uri": nb_uri,
                        "notebookType": "jupyter-notebook",
                        "version": 1,
                        "cells": [
                            {"kind": 2, "document": c0},
                            {"kind": 2, "document": c1},
                        ],
                    },
                    "cellTextDocuments": [
                        {
                            "uri": c0,
                            "languageId": "mojo",
                            "version": 1,
                            "text": "def nb_helper() -> Int:\n    return 7",
                        },
                        {
                            "uri": c1,
                            "languageId": "mojo",
                            "version": 1,
                            "text": "var bad_nb: Int = \"oops\"\nvar ok_nb = nb_helper()",
                        },
                    ],
                },
            )
            sync = client.request("$/sync", {}, timeout=15.0)
            _assert("error" not in sync, f"$/sync failed: {sync}")
            _assert(
                c1 in client.diagnostics and len(client.diagnostics[c1]) >= 1,
                f"expected deleted cell c1 to have >=1 diagnostic before deletion, got {client.diagnostics.get(c1)!r}",
            )
            hov_nb = client.request(
                "textDocument/hover",
                {
                    "textDocument": {"uri": c1},
                    "position": {"line": 1, "character": 14},
                },
                timeout=15.0,
            )
            _assert(
                "nb_helper" in _hover_text(hov_nb),
                f"notebook cross-cell hover failed: {hov_nb}",
            )
            def_nb = client.request(
                "textDocument/definition",
                {
                    "textDocument": {"uri": c1},
                    "position": {"line": 1, "character": 14},
                },
                timeout=15.0,
            )
            _assert(
                any(u == c0 for u, _ in _def_targets(def_nb)),
                f"notebook cross-cell definition failed: {def_nb}",
            )
            # Reorder [c0, c1] -> [c1, c0] via cells.structure.array (no didOpen/didClose)
            client.notify(
                "notebookDocument/didChange",
                {
                    "notebookDocument": {"uri": nb_uri, "version": 2},
                    "change": {
                        "cells": {
                            "structure": {
                                "array": {
                                    "start": 0,
                                    "deleteCount": 2,
                                    "cells": [
                                        {"kind": 2, "document": c1},
                                        {"kind": 2, "document": c0},
                                    ],
                                }
                            }
                        }
                    },
                },
            )
            sync_ro = client.request("$/sync", {}, timeout=15.0)
            _assert("error" not in sync_ro, f"$/sync after reorder failed: {sync_ro}")
            hov_ro = client.request(
                "textDocument/hover",
                {
                    "textDocument": {"uri": c0},
                    "position": {"line": 0, "character": 6},
                },
                timeout=15.0,
            )
            _assert(
                "nb_helper" in _hover_text(hov_ro),
                f"notebook hover after reorder failed (text wiped?): {hov_ro}",
            )
            _assert(
                c1 in client.diagnostics and len(client.diagnostics[c1]) >= 1,
                f"expected c1 diagnostic preserved after reorder, got {client.diagnostics.get(c1)!r}",
            )
            # Delete c1 (now at index 0 after reorder)
            client.notify(
                "notebookDocument/didChange",
                {
                    "notebookDocument": {"uri": nb_uri, "version": 2},
                    "change": {
                        "cells": {
                            "structure": {
                                "array": {"start": 0, "deleteCount": 1, "cells": []},
                                "didClose": [{"uri": c1}],
                            }
                        }
                    },
                },
            )
            # Deleted cell c1 must receive an empty publishDiagnostics notification
            deadline_c1 = time.monotonic() + 10.0
            while time.monotonic() < deadline_c1:
                if c1 in client.diagnostics and len(client.diagnostics[c1]) == 0:
                    break
                msg_c1 = client.read_message(min(0.5, max(0.05, deadline_c1 - time.monotonic())))
                if msg_c1 is None:
                    break
            _assert(
                c1 in client.diagnostics and len(client.diagnostics[c1]) == 0,
                f"expected deleted notebook cell c1 diagnostics cleared, got {client.diagnostics.get(c1)!r}",
            )
            client.notify(
                "notebookDocument/didClose",
                {
                    "notebookDocument": {"uri": nb_uri},
                    "cellTextDocuments": [{"uri": c0}],
                },
            )

            # 2b. Mixed Python+Mojo notebookDocument/didOpen (0 Python diags, 0 Python ws symbols)
            #     + cross-cell unterminated triple-quote produces non-inverted range (end >= start)
            mix_nb_uri = (td_path / "mix.ipynb").as_uri()
            m_py = f"vscode-notebook-cell:{(td_path / 'mix.ipynb').as_posix()}#py"
            m_mo0 = f"vscode-notebook-cell:{(td_path / 'mix.ipynb').as_posix()}#mo0"
            m_mo1 = f"vscode-notebook-cell:{(td_path / 'mix.ipynb').as_posix()}#mo1"
            client.notify(
                "notebookDocument/didOpen",
                {
                    "notebookDocument": {
                        "uri": mix_nb_uri,
                        "notebookType": "jupyter-notebook",
                        "version": 1,
                        "cells": [
                            {"kind": 2, "document": m_py},
                            {"kind": 2, "document": m_mo0},
                            {"kind": 2, "document": m_mo1},
                        ],
                    },
                    "cellTextDocuments": [
                        {
                            "uri": m_py,
                            "languageId": "python",
                            "version": 1,
                            "text": "import os\ndef py_only_leak_sym():\n    return 1\n",
                        },
                        {
                            "uri": m_mo0,
                            "languageId": "mojo",
                            "version": 1,
                            "text": 'var s = """abc',
                        },
                        {
                            "uri": m_mo1,
                            "languageId": "mojo",
                            "version": 1,
                            "text": "var mo_ok = 1",
                        },
                    ],
                },
            )
            sync_mix = client.request("$/sync", {}, timeout=15.0)
            _assert("error" not in sync_mix, f"$/sync mix failed: {sync_mix}")
            _assert(
                len(client.diagnostics.get(m_py, [])) == 0,
                f"Python cell must emit 0 Mojo diagnostics, got {client.diagnostics.get(m_py)!r}",
            )
            ws_py = client.request(
                "workspace/symbol", {"query": "py_only_leak_sym"}, timeout=15.0
            )
            _assert(
                "py_only_leak_sym" not in _symbol_names(ws_py),
                f"Python cell symbol leaked into workspace/symbol: {ws_py}",
            )
            mo0_diags = client.diagnostics.get(m_mo0, [])
            _assert(
                len(mo0_diags) >= 1,
                f"expected unterminated triple-quote diag on m_mo0, got {mo0_diags!r}",
            )
            for md in mo0_diags:
                rng = md["range"]
                s_pos = (rng["start"]["line"], rng["start"]["character"])
                e_pos = (rng["end"]["line"], rng["end"]["character"])
                _assert(
                    e_pos >= s_pos,
                    f"inverted cross-cell diagnostic range on m_mo0: {rng!r}",
                )
            client.notify(
                "notebookDocument/didClose",
                {
                    "notebookDocument": {"uri": mix_nb_uri},
                    "cellTextDocuments": [{"uri": m_py}, {"uri": m_mo0}, {"uri": m_mo1}],
                },
            )

            # 2c. Live stdio: (a) is_mojo_code True -> False clears stale diagnostics
            #     (both via didOpen languageId="python" and kind 2 -> 1 without didOpen),
            #     (b) unclosed re-open [r0, r1] -> [r2] clears dropped cell diagnostics.
            flip_nb_uri = (td_path / "flip.ipynb").as_uri()
            f0 = f"vscode-notebook-cell:{(td_path / 'flip.ipynb').as_posix()}#f0"
            f1 = f"vscode-notebook-cell:{(td_path / 'flip.ipynb').as_posix()}#f1"
            client.notify(
                "notebookDocument/didOpen",
                {
                    "notebookDocument": {
                        "uri": flip_nb_uri,
                        "notebookType": "jupyter-notebook",
                        "version": 1,
                        "cells": [
                            {"kind": 2, "document": f0},
                            {"kind": 2, "document": f1},
                        ],
                    },
                    "cellTextDocuments": [
                        {
                            "uri": f0,
                            "languageId": "mojo",
                            "version": 1,
                            "text": 'var e0: Int = "bad0"',
                        },
                        {
                            "uri": f1,
                            "languageId": "mojo",
                            "version": 1,
                            "text": 'var e1: Int = "bad1"',
                        },
                    ],
                },
            )
            _assert("error" not in client.request("$/sync", {}, timeout=15.0), "$/sync flip open failed")
            _assert(len(client.diagnostics.get(f0, [])) >= 1, f"expected initial f0 diag, got {client.diagnostics.get(f0)!r}")
            _assert(len(client.diagnostics.get(f1, [])) >= 1, f"expected initial f1 diag, got {client.diagnostics.get(f1)!r}")

            client.notify(
                "notebookDocument/didChange",
                {
                    "notebookDocument": {"uri": flip_nb_uri, "version": 2},
                    "change": {
                        "cells": {
                            "structure": {
                                "array": {
                                    "start": 0,
                                    "deleteCount": 1,
                                    "cells": [{"kind": 2, "document": f0}],
                                },
                                "didOpen": [
                                    {
                                        "uri": f0,
                                        "languageId": "python",
                                        "version": 2,
                                        "text": "e0 = 1",
                                    }
                                ],
                            }
                        }
                    },
                },
            )
            _assert("error" not in client.request("$/sync", {}, timeout=15.0), "$/sync flip python failed")
            _assert(
                f0 in client.diagnostics and len(client.diagnostics[f0]) == 0,
                f"expected flipped Python cell f0 diagnostics cleared, got {client.diagnostics.get(f0)!r}",
            )
            _assert(
                len(client.diagnostics.get(f1, [])) >= 1,
                f"expected unflipped cell f1 to keep diag, got {client.diagnostics.get(f1)!r}",
            )

            client.notify(
                "notebookDocument/didChange",
                {
                    "notebookDocument": {"uri": flip_nb_uri, "version": 3},
                    "change": {
                        "cells": {
                            "structure": {
                                "array": {
                                    "start": 1,
                                    "deleteCount": 1,
                                    "cells": [{"kind": 1, "document": f1}],
                                }
                            }
                        }
                    },
                },
            )
            _assert("error" not in client.request("$/sync", {}, timeout=15.0), "$/sync flip kind 1 failed")
            _assert(
                f1 in client.diagnostics and len(client.diagnostics[f1]) == 0,
                f"expected kind 2->1 cell f1 diagnostics cleared, got {client.diagnostics.get(f1)!r}",
            )
            client.notify(
                "notebookDocument/didChange",
                {
                    "notebookDocument": {"uri": flip_nb_uri, "version": 4},
                    "change": {
                        "cells": {
                            "structure": {
                                "array": {
                                    "start": 1,
                                    "deleteCount": 1,
                                    "cells": [{"kind": 2, "document": f1}],
                                }
                            }
                        }
                    },
                },
            )
            _assert("error" not in client.request("$/sync", {}, timeout=15.0), "$/sync flip kind 2 failed")
            _assert(
                len(client.diagnostics.get(f1, [])) >= 1,
                f"expected kind 1->2 cell f1 diagnostics restored, got {client.diagnostics.get(f1)!r}",
            )
            client.notify(
                "notebookDocument/didClose",
                {
                    "notebookDocument": {"uri": flip_nb_uri},
                    "cellTextDocuments": [{"uri": f0}, {"uri": f1}],
                },
            )

            ro_nb_uri = (td_path / "reopen.ipynb").as_uri()
            r0 = f"vscode-notebook-cell:{(td_path / 'reopen.ipynb').as_posix()}#r0"
            r1 = f"vscode-notebook-cell:{(td_path / 'reopen.ipynb').as_posix()}#r1"
            r2 = f"vscode-notebook-cell:{(td_path / 'reopen.ipynb').as_posix()}#r2"
            client.notify(
                "notebookDocument/didOpen",
                {
                    "notebookDocument": {
                        "uri": ro_nb_uri,
                        "notebookType": "jupyter-notebook",
                        "version": 1,
                        "cells": [
                            {"kind": 2, "document": r0},
                            {"kind": 2, "document": r1},
                        ],
                    },
                    "cellTextDocuments": [
                        {
                            "uri": r0,
                            "languageId": "mojo",
                            "version": 1,
                            "text": 'var r0_e: Int = "re0"',
                        },
                        {
                            "uri": r1,
                            "languageId": "mojo",
                            "version": 1,
                            "text": 'var r1_e: Int = "re1"',
                        },
                    ],
                },
            )
            _assert("error" not in client.request("$/sync", {}, timeout=15.0), "$/sync reopen 1 failed")
            _assert(len(client.diagnostics.get(r0, [])) >= 1, f"expected initial r0 diag, got {client.diagnostics.get(r0)!r}")
            _assert(len(client.diagnostics.get(r1, [])) >= 1, f"expected initial r1 diag, got {client.diagnostics.get(r1)!r}")

            client.notify(
                "notebookDocument/didOpen",
                {
                    "notebookDocument": {
                        "uri": ro_nb_uri,
                        "notebookType": "jupyter-notebook",
                        "version": 2,
                        "cells": [{"kind": 2, "document": r2}],
                    },
                    "cellTextDocuments": [
                        {
                            "uri": r2,
                            "languageId": "mojo",
                            "version": 1,
                            "text": "var r2_ok = 1",
                        }
                    ],
                },
            )
            _assert("error" not in client.request("$/sync", {}, timeout=15.0), "$/sync reopen 2 failed")
            _assert(
                r0 in client.diagnostics and len(client.diagnostics[r0]) == 0,
                f"expected dropped cell r0 diagnostics cleared on unclosed re-open, got {client.diagnostics.get(r0)!r}",
            )
            _assert(
                r1 in client.diagnostics and len(client.diagnostics[r1]) == 0,
                f"expected dropped cell r1 diagnostics cleared on unclosed re-open, got {client.diagnostics.get(r1)!r}",
            )
            client.notify(
                "notebookDocument/didClose",
                {
                    "notebookDocument": {"uri": ro_nb_uri},
                    "cellTextDocuments": [{"uri": r2}],
                },
            )

            # 3. Fast Phase-A visible-range publish + strict live in-flight $/cancelRequest on >2000-line file
            big = td_path / "big_cancel.mojo"
            big_lines = ["def bad_top() -> Int:\n    return (\n\n"]
            big_lines.extend(
                [f"def fn_{i}(x: Int) -> Int:\n    return x + {i}\n" for i in range(1100)]
            )
            big_txt = "".join(big_lines)
            big.write_text(big_txt, encoding="utf-8")
            big_uri = big.as_uri()
            t_open = time.monotonic()
            client.notify(
                "textDocument/didOpen",
                {
                    "textDocument": {
                        "uri": big_uri,
                        "languageId": "mojo",
                        "version": 1,
                        "text": big_txt,
                    }
                },
            )
            # Cancel textDocument/diagnostic immediately while didOpen diag job is queued/running
            req_id = client._next_id
            client._next_id += 1
            client.send(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "method": "textDocument/diagnostic",
                    "params": {"textDocument": {"uri": big_uri}},
                }
            )
            client.notify("$/cancelRequest", {"id": req_id})
            t0 = time.monotonic()
            deadline = t0 + 15.0
            resp: dict[str, object] = {}
            while time.monotonic() < deadline:
                msg_r = client.read_message(min(0.5, max(0.05, deadline - time.monotonic())))
                if msg_r is None:
                    break
                if msg_r.get("id") == req_id:
                    resp = msg_r
                    break
            elapsed = time.monotonic() - t0
            _assert(bool(resp), f"did not receive response for cancelled request {req_id}")
            _assert(
                elapsed < 10.0,
                f"cancelled diagnostic took too long: {elapsed:.2f}s",
            )
            _assert(
                "error" in resp and isinstance(resp["error"], dict),
                f"expected -32800 error response for cancelled request, got {resp}",
            )
            err_obj = resp["error"]
            assert isinstance(err_obj, dict)
            _assert(
                err_obj["code"] == -32800,
                f"expected -32800 RequestCancelled, got {resp}",
            )
            # Also assert Phase-A visible-range publishDiagnostics arrived quickly for big_cancel.mojo
            deadline_pa = t_open + 5.0
            while time.monotonic() < deadline_pa:
                if big_uri in client.diagnostics and len(client.diagnostics[big_uri]) >= 1:
                    break
                msg_pa = client.read_message(min(0.5, max(0.05, deadline_pa - time.monotonic())))
                if msg_pa is None:
                    break
            pa_diags = client.diagnostics.get(big_uri, [])
            _assert(
                len(pa_diags) >= 1 and pa_diags[0]["range"]["start"]["line"] <= 5,
                f"expected Phase-A visible-range diagnostic near line 0..5, got {pa_diags!r}",
            )
        finally:
            rc = client.shutdown()
            _assert(rc == 0, f"expected clean exit 0, got {rc}")

        # 4. exit without shutdown must return 1
        proc = subprocess.Popen(
            [str(DEFAULT_V4_BIN), "--disable-prebuilt-packages"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        msg = json.dumps({"jsonrpc": "2.0", "method": "exit", "params": None}).encode("utf-8")
        frame = f"Content-Length: {len(msg)}\r\n\r\n".encode("ascii") + msg
        assert proc.stdin is not None
        proc.stdin.write(frame)
        proc.stdin.flush()
        proc.stdin.close()
        exit_rc = proc.wait(timeout=10.0)
        _assert(exit_rc == 1, f"exit without shutdown expected 1, got {exit_rc}")
    print("[PASS] test_wave4_cancel_notebook_and_ws_symbols")


def test_wave4_r4_notebook_bursts() -> None:
    def _pull_diag_count(client: LspClient, uri: str) -> int:
        resp = client.request(
            "textDocument/diagnostic",
            {"textDocument": {"uri": uri}},
            timeout=15.0,
        )
        _assert("error" not in resp, f"pull diagnostic failed for {uri}: {resp}")
        result = resp.get("result", {})
        assert isinstance(result, dict)
        items = result.get("items", [])
        assert isinstance(items, list)
        return len(items)

    with tempfile.TemporaryDirectory(prefix="mo_lsp_w4r4_") as td:
        td_path = Path(td)
        client = LspClient(
            "mo-lsp",
            [str(DEFAULT_V4_BIN), "--disable-prebuilt-packages", "-I", str(td_path)],
            os.environ.copy(),
            td_path,
        )
        try:
            init = client.initialize(td_path.as_uri(), timeout=15.0)
            _assert("error" not in init, f"init failed: {init}")

            # 1. Rapid Mojo(err) -> Python -> Mojo(err) burst (10 trials)
            mp_nb = (td_path / "mpm.ipynb").as_uri()
            mc0 = f"vscode-notebook-cell:{(td_path / 'mpm.ipynb').as_posix()}#c0"
            ver = 1
            client.notify(
                "notebookDocument/didOpen",
                {
                    "notebookDocument": {
                        "uri": mp_nb,
                        "notebookType": "jupyter-notebook",
                        "version": ver,
                        "cells": [{"kind": 2, "document": mc0}],
                    },
                    "cellTextDocuments": [
                        {
                            "uri": mc0,
                            "languageId": "mojo",
                            "version": ver,
                            "text": 'var x: Int = "mpmerr"',
                        }
                    ],
                },
            )
            _assert("error" not in client.request("$/sync", {}, timeout=15.0), "$/sync mpm init failed")
            _assert(len(client.diagnostics.get(mc0, [])) == 1, f"expected initial mc0 diag, got {client.diagnostics.get(mc0)!r}")
            for trial in range(10):
                ver += 1
                client.notify(
                    "notebookDocument/didChange",
                    {
                        "notebookDocument": {"uri": mp_nb, "version": ver},
                        "change": {
                            "cells": {
                                "structure": {
                                    "array": {"start": 0, "deleteCount": 1, "cells": [{"kind": 2, "document": mc0}]},
                                    "didOpen": [{"uri": mc0, "languageId": "python", "version": ver, "text": "x = 1"}],
                                }
                            }
                        },
                    },
                )
                ver += 1
                client.notify(
                    "notebookDocument/didChange",
                    {
                        "notebookDocument": {"uri": mp_nb, "version": ver},
                        "change": {
                            "cells": {
                                "structure": {
                                    "array": {"start": 0, "deleteCount": 1, "cells": [{"kind": 2, "document": mc0}]},
                                    "didOpen": [
                                        {
                                            "uri": mc0,
                                            "languageId": "mojo",
                                            "version": ver,
                                            "text": 'var x: Int = "mpmerr"',
                                        }
                                    ],
                                }
                            }
                        },
                    },
                )
                _assert("error" not in client.request("$/sync", {}, timeout=15.0), f"$/sync mpm trial {trial} failed")
                pull_n = _pull_diag_count(client, mc0)
                push_n = len(client.diagnostics.get(mc0, []))
                _assert(
                    pull_n == 1 and push_n == pull_n,
                    f"mpm trial {trial}: pushed {push_n} != pull {pull_n}, diags={client.diagnostics.get(mc0)!r}",
                )
            client.notify(
                "notebookDocument/didClose",
                {"notebookDocument": {"uri": mp_nb}, "cellTextDocuments": [{"uri": mc0}]},
            )

            # 2. Rapid kind: 2 -> 1 -> 2 burst (2-cell notebook)
            kb_nb = (td_path / "kindburst.ipynb").as_uri()
            kc0 = f"vscode-notebook-cell:{(td_path / 'kindburst.ipynb').as_posix()}#c0"
            kc1 = f"vscode-notebook-cell:{(td_path / 'kindburst.ipynb').as_posix()}#c1"
            client.notify(
                "notebookDocument/didOpen",
                {
                    "notebookDocument": {
                        "uri": kb_nb,
                        "notebookType": "jupyter-notebook",
                        "version": 1,
                        "cells": [{"kind": 2, "document": kc0}, {"kind": 2, "document": kc1}],
                    },
                    "cellTextDocuments": [
                        {"uri": kc0, "languageId": "mojo", "version": 1, "text": 'var k0: Int = "kberr"'},
                        {"uri": kc1, "languageId": "mojo", "version": 1, "text": "var k1 = 1"},
                    ],
                },
            )
            _assert("error" not in client.request("$/sync", {}, timeout=15.0), "$/sync kb init failed")
            client.notify(
                "notebookDocument/didChange",
                {
                    "notebookDocument": {"uri": kb_nb, "version": 2},
                    "change": {
                        "cells": {
                            "structure": {
                                "array": {"start": 0, "deleteCount": 1, "cells": [{"kind": 1, "document": kc0}]}
                            }
                        }
                    },
                },
            )
            client.notify(
                "notebookDocument/didChange",
                {
                    "notebookDocument": {"uri": kb_nb, "version": 3},
                    "change": {
                        "cells": {
                            "structure": {
                                "array": {"start": 0, "deleteCount": 1, "cells": [{"kind": 2, "document": kc0}]}
                            }
                        }
                    },
                },
            )
            _assert("error" not in client.request("$/sync", {}, timeout=15.0), "$/sync kb burst failed")
            pull_n = _pull_diag_count(client, kc0)
            push_n = len(client.diagnostics.get(kc0, []))
            _assert(
                pull_n == 1 and push_n == pull_n,
                f"kind 2->1->2 burst: pushed {push_n} != pull {pull_n}, diags={client.diagnostics.get(kc0)!r}",
            )
            client.notify(
                "notebookDocument/didClose",
                {"notebookDocument": {"uri": kb_nb}, "cellTextDocuments": [{"uri": kc0}, {"uri": kc1}]},
            )

            # 3. Rapid remove + re-add burst (2-cell notebook)
            rm_nb = (td_path / "rmburst.ipynb").as_uri()
            rc0 = f"vscode-notebook-cell:{(td_path / 'rmburst.ipynb').as_posix()}#c0"
            rc1 = f"vscode-notebook-cell:{(td_path / 'rmburst.ipynb').as_posix()}#c1"
            client.notify(
                "notebookDocument/didOpen",
                {
                    "notebookDocument": {
                        "uri": rm_nb,
                        "notebookType": "jupyter-notebook",
                        "version": 1,
                        "cells": [{"kind": 2, "document": rc0}, {"kind": 2, "document": rc1}],
                    },
                    "cellTextDocuments": [
                        {"uri": rc0, "languageId": "mojo", "version": 1, "text": 'var r0: Int = "rmerr"'},
                        {"uri": rc1, "languageId": "mojo", "version": 1, "text": "var r1 = 1"},
                    ],
                },
            )
            _assert("error" not in client.request("$/sync", {}, timeout=15.0), "$/sync rm init failed")
            client.notify(
                "notebookDocument/didChange",
                {
                    "notebookDocument": {"uri": rm_nb, "version": 2},
                    "change": {
                        "cells": {
                            "structure": {
                                "array": {"start": 0, "deleteCount": 1, "cells": []},
                                "didClose": [{"uri": rc0}],
                            }
                        }
                    },
                },
            )
            client.notify(
                "notebookDocument/didChange",
                {
                    "notebookDocument": {"uri": rm_nb, "version": 3},
                    "change": {
                        "cells": {
                            "structure": {
                                "array": {"start": 0, "deleteCount": 0, "cells": [{"kind": 2, "document": rc0}]},
                                "didOpen": [
                                    {
                                        "uri": rc0,
                                        "languageId": "mojo",
                                        "version": 2,
                                        "text": 'var r0: Int = "rmerr"',
                                    }
                                ],
                            }
                        }
                    },
                },
            )
            _assert("error" not in client.request("$/sync", {}, timeout=15.0), "$/sync rm burst failed")
            pull_n = _pull_diag_count(client, rc0)
            push_n = len(client.diagnostics.get(rc0, []))
            _assert(
                pull_n == 1 and push_n == pull_n,
                f"remove+re-add burst: pushed {push_n} != pull {pull_n}, diags={client.diagnostics.get(rc0)!r}",
            )
            client.notify(
                "notebookDocument/didClose",
                {"notebookDocument": {"uri": rm_nb}, "cellTextDocuments": [{"uri": rc0}, {"uri": rc1}]},
            )

            # 4. Unclosed notebook re-open [c0(err)] -> [c0(py)] -> [c0(err)] burst (5 trials)
            rb_nb = (td_path / "reopenburst.ipynb").as_uri()
            bc0 = f"vscode-notebook-cell:{(td_path / 'reopenburst.ipynb').as_posix()}#c0"
            rver = 1
            client.notify(
                "notebookDocument/didOpen",
                {
                    "notebookDocument": {
                        "uri": rb_nb,
                        "notebookType": "jupyter-notebook",
                        "version": rver,
                        "cells": [{"kind": 2, "document": bc0}],
                    },
                    "cellTextDocuments": [
                        {"uri": bc0, "languageId": "mojo", "version": rver, "text": 'var b0: Int = "rberr"'}
                    ],
                },
            )
            _assert("error" not in client.request("$/sync", {}, timeout=15.0), "$/sync rb init failed")
            for trial in range(5):
                rver += 1
                client.notify(
                    "notebookDocument/didOpen",
                    {
                        "notebookDocument": {
                            "uri": rb_nb,
                            "notebookType": "jupyter-notebook",
                            "version": rver,
                            "cells": [{"kind": 2, "document": bc0}],
                        },
                        "cellTextDocuments": [
                            {"uri": bc0, "languageId": "python", "version": rver, "text": "b0 = 1"}
                        ],
                    },
                )
                rver += 1
                client.notify(
                    "notebookDocument/didOpen",
                    {
                        "notebookDocument": {
                            "uri": rb_nb,
                            "notebookType": "jupyter-notebook",
                            "version": rver,
                            "cells": [{"kind": 2, "document": bc0}],
                        },
                        "cellTextDocuments": [
                            {
                                "uri": bc0,
                                "languageId": "mojo",
                                "version": rver,
                                "text": 'var b0: Int = "rberr"',
                            }
                        ],
                    },
                )
                _assert("error" not in client.request("$/sync", {}, timeout=15.0), f"$/sync rb trial {trial} failed")
                pull_n = _pull_diag_count(client, bc0)
                push_n = len(client.diagnostics.get(bc0, []))
                _assert(
                    pull_n == 1 and push_n == pull_n,
                    f"reopen burst trial {trial}: pushed {push_n} != pull {pull_n}, diags={client.diagnostics.get(bc0)!r}",
                )
            client.notify(
                "notebookDocument/didClose",
                {"notebookDocument": {"uri": rb_nb}, "cellTextDocuments": [{"uri": bc0}]},
            )
        finally:
            rc = client.shutdown()
            _assert(rc == 0, f"expected clean exit 0, got {rc}")
    print("[PASS] test_wave4_r4_notebook_bursts")


def test_wave4_r5_phase_b_reopen_and_save() -> None:
    def _pull_diags(client: LspClient, uri: str) -> list[dict[str, object]]:
        resp = client.request(
            "textDocument/diagnostic",
            {"textDocument": {"uri": uri}},
            timeout=20.0,
        )
        _assert("error" not in resp, f"pull diagnostic failed for {uri}: {resp}")
        result = resp.get("result", {})
        assert isinstance(result, dict)
        items = result.get("items", [])
        assert isinstance(items, list)
        return items

    def _make_sbox_source(total_lines: int = 2085, with_errors: bool = False) -> str:
        lines = [
            "struct SBox:",
            "    var v: Int",
            "    def __init__(out self, v: Int):",
            "        self.v = v",
            "",
        ]
        if with_errors:
            lines.extend(["def err_top() -> Int:", '    return "AB_TOP"', ""])
        for i in range(120):
            lines.append(f"def use_sbox_{i}() -> Int:")
            lines.append(f"    return SBox({i}).v")
        pad_idx = 0
        while len(lines) < total_lines - (3 if with_errors else 0):
            lines.append(f"comptime _PAD_SB_{pad_idx}: Int = {pad_idx}")
            pad_idx += 1
        if with_errors:
            lines.extend(["def err_bot() -> Int:", '    return "AB_BOT"', ""])
        return "\n".join(lines) + "\n"

    def _make_f_source(param_name: str, typ: str, call_lit: str, total_lines: int = 2055) -> str:
        lines = [
            f"def f({param_name}: {typ}) -> {typ}:",
            f"    return {param_name}",
            f"def call_f() -> {typ}:",
            f"    return f({call_lit})",
            "",
        ]
        pad_idx = 0
        while len(lines) < total_lines:
            lines.append(f"comptime _PAD_F_{pad_idx}: Int = {pad_idx}")
            pad_idx += 1
        return "\n".join(lines) + "\n"

    f_int_short = "def f(x: Int) -> Int:\n    return x\n"
    f_int_2055 = _make_f_source("x", "Int", "1", 2055)
    f_str_2055 = _make_f_source("s", "String", '"hi"', 2055)
    sbox_valid_2085 = _make_sbox_source(2085, with_errors=False)
    sbox_err_2085 = _make_sbox_source(2085, with_errors=True)

    with tempfile.TemporaryDirectory(prefix="mo_lsp_w4r5_") as td:
        td_path = Path(td)
        client = LspClient(
            "mo-lsp",
            [str(DEFAULT_V4_BIN), "--disable-prebuilt-packages", "-I", str(td_path)],
            os.environ.copy(),
            td_path,
        )
        try:
            init = client.initialize(td_path.as_uri(), timeout=15.0)
            _assert("error" not in init, f"init failed: {init}")

            # 1a. Unclosed notebookDocument/didOpen: py -> valid SBox (2085L)
            nb1_path = td_path / "r5_sbox.ipynb"
            nb1 = nb1_path.as_uri()
            c1 = f"vscode-notebook-cell:{nb1_path.as_posix()}#c0"
            client.notify(
                "notebookDocument/didOpen",
                {
                    "notebookDocument": {
                        "uri": nb1,
                        "notebookType": "jupyter-notebook",
                        "version": 1,
                        "cells": [{"kind": 2, "document": c1}],
                    },
                    "cellTextDocuments": [
                        {"uri": c1, "languageId": "python", "version": 1, "text": "x = 1"}
                    ],
                },
            )
            _assert("error" not in client.request("$/sync", {}, timeout=20.0), "$/sync nb1 py failed")
            client.notify(
                "notebookDocument/didOpen",
                {
                    "notebookDocument": {
                        "uri": nb1,
                        "notebookType": "jupyter-notebook",
                        "version": 2,
                        "cells": [{"kind": 2, "document": c1}],
                    },
                    "cellTextDocuments": [
                        {"uri": c1, "languageId": "mojo", "version": 2, "text": sbox_valid_2085}
                    ],
                },
            )
            _assert("error" not in client.request("$/sync", {}, timeout=20.0), "$/sync nb1 sbox failed")
            pull1 = _pull_diags(client, c1)
            push1 = client.diagnostics.get(c1, [])
            _assert(len(pull1) == 0 and len(push1) == 0, f"nb1 py->sbox 2085L expected 0 diags, pull={pull1!r} push={push1!r}")
            client.notify(
                "notebookDocument/didClose",
                {"notebookDocument": {"uri": nb1}, "cellTextDocuments": [{"uri": c1}]},
            )

            # 1b. Unclosed notebookDocument/didOpen: f(Int) -> valid f(String) (2055L)
            nb2_path = td_path / "r5_f.ipynb"
            nb2 = nb2_path.as_uri()
            c2 = f"vscode-notebook-cell:{nb2_path.as_posix()}#c0"
            client.notify(
                "notebookDocument/didOpen",
                {
                    "notebookDocument": {
                        "uri": nb2,
                        "notebookType": "jupyter-notebook",
                        "version": 1,
                        "cells": [{"kind": 2, "document": c2}],
                    },
                    "cellTextDocuments": [
                        {"uri": c2, "languageId": "mojo", "version": 1, "text": f_int_short}
                    ],
                },
            )
            _assert("error" not in client.request("$/sync", {}, timeout=20.0), "$/sync nb2 f_int failed")
            client.notify(
                "notebookDocument/didOpen",
                {
                    "notebookDocument": {
                        "uri": nb2,
                        "notebookType": "jupyter-notebook",
                        "version": 2,
                        "cells": [{"kind": 2, "document": c2}],
                    },
                    "cellTextDocuments": [
                        {"uri": c2, "languageId": "mojo", "version": 2, "text": f_str_2055}
                    ],
                },
            )
            _assert("error" not in client.request("$/sync", {}, timeout=20.0), "$/sync nb2 f_str failed")
            pull2 = _pull_diags(client, c2)
            push2 = client.diagnostics.get(c2, [])
            _assert(len(pull2) == 0 and len(push2) == 0, f"nb2 f(Int)->f(String) 2055L expected 0 diags, pull={pull2!r} push={push2!r}")
            client.notify(
                "notebookDocument/didClose",
                {"notebookDocument": {"uri": nb2}, "cellTextDocuments": [{"uri": c2}]},
            )

            # 2a. Unclosed regular .mojo textDocument/didOpen: f(Int) -> valid f(String) (2055L)
            reopen_file = td_path / "r5_reopen.mojo"
            reopen_uri = reopen_file.as_uri()
            client.notify(
                "textDocument/didOpen",
                {"textDocument": {"uri": reopen_uri, "languageId": "mojo", "version": 1, "text": f_int_short}},
            )
            _assert("error" not in client.request("$/sync", {}, timeout=20.0), "$/sync reopen v1 failed")
            client.notify(
                "textDocument/didOpen",
                {"textDocument": {"uri": reopen_uri, "languageId": "mojo", "version": 2, "text": f_str_2055}},
            )
            _assert("error" not in client.request("$/sync", {}, timeout=20.0), "$/sync reopen v2 failed")
            pull3 = _pull_diags(client, reopen_uri)
            push3 = client.diagnostics.get(reopen_uri, [])
            _assert(len(pull3) == 0 and len(push3) == 0, f"reopen f(Int)->f(String) 2055L expected 0 diags, pull={pull3!r} push={push3!r}")
            client.notify("textDocument/didClose", {"textDocument": {"uri": reopen_uri}})

            # 2b. Unclosed regular .mojo big->big textDocument/didOpen: f(Int) 2055L -> f(String) 2055L
            big_file = td_path / "r5_big_reopen.mojo"
            big_uri = big_file.as_uri()
            client.notify(
                "textDocument/didOpen",
                {"textDocument": {"uri": big_uri, "languageId": "mojo", "version": 1, "text": f_int_2055}},
            )
            _assert("error" not in client.request("$/sync", {}, timeout=20.0), "$/sync big reopen v1 failed")
            client.notify(
                "textDocument/didOpen",
                {"textDocument": {"uri": big_uri, "languageId": "mojo", "version": 2, "text": f_str_2055}},
            )
            _assert("error" not in client.request("$/sync", {}, timeout=20.0), "$/sync big reopen v2 failed")
            pull3b = _pull_diags(client, big_uri)
            push3b = client.diagnostics.get(big_uri, [])
            _assert(len(pull3b) == 0 and len(push3b) == 0, f"big reopen f(Int)->f(String) 2055L expected 0 diags, pull={pull3b!r} push={push3b!r}")
            client.notify("textDocument/didClose", {"textDocument": {"uri": big_uri}})

            # 3. Regular .mojo textDocument/didSave with text: f(Int) -> valid f(String) (2055L)
            save_file = td_path / "r5_save.mojo"
            save_file.write_text(f_int_short, encoding="utf-8")
            save_uri = save_file.as_uri()
            client.notify(
                "textDocument/didOpen",
                {"textDocument": {"uri": save_uri, "languageId": "mojo", "version": 1, "text": f_int_short}},
            )
            _assert("error" not in client.request("$/sync", {}, timeout=20.0), "$/sync save v1 failed")
            save_file.write_text(f_str_2055, encoding="utf-8")
            client.notify(
                "textDocument/didSave",
                {"textDocument": {"uri": save_uri}, "text": f_str_2055},
            )
            _assert("error" not in client.request("$/sync", {}, timeout=20.0), "$/sync save v2 failed")
            pull4 = _pull_diags(client, save_uri)
            push4 = client.diagnostics.get(save_uri, [])
            _assert(len(pull4) == 0 and len(push4) == 0, f"didSave f(Int)->f(String) 2055L expected 0 diags, pull={pull4!r} push={push4!r}")
            client.notify("textDocument/didClose", {"textDocument": {"uri": save_uri}})

            # 4. Rapid M(err 2085L) -> P -> M(valid 2085L) burst (10 trials)
            burst_path = td_path / "r5_burst.ipynb"
            burst_nb = burst_path.as_uri()
            bc0 = f"vscode-notebook-cell:{burst_path.as_posix()}#c0"
            bver = 1
            for trial in range(10):
                bver += 1
                client.notify(
                    "notebookDocument/didOpen",
                    {
                        "notebookDocument": {
                            "uri": burst_nb,
                            "notebookType": "jupyter-notebook",
                            "version": bver,
                            "cells": [{"kind": 2, "document": bc0}],
                        },
                        "cellTextDocuments": [
                            {"uri": bc0, "languageId": "mojo", "version": bver, "text": sbox_err_2085}
                        ],
                    },
                )
                bver += 1
                client.notify(
                    "notebookDocument/didOpen",
                    {
                        "notebookDocument": {
                            "uri": burst_nb,
                            "notebookType": "jupyter-notebook",
                            "version": bver,
                            "cells": [{"kind": 2, "document": bc0}],
                        },
                        "cellTextDocuments": [
                            {"uri": bc0, "languageId": "python", "version": bver, "text": "x = 1"}
                        ],
                    },
                )
                bver += 1
                client.notify(
                    "notebookDocument/didOpen",
                    {
                        "notebookDocument": {
                            "uri": burst_nb,
                            "notebookType": "jupyter-notebook",
                            "version": bver,
                            "cells": [{"kind": 2, "document": bc0}],
                        },
                        "cellTextDocuments": [
                            {"uri": bc0, "languageId": "mojo", "version": bver, "text": sbox_valid_2085}
                        ],
                    },
                )
                _assert("error" not in client.request("$/sync", {}, timeout=20.0), f"$/sync burst trial {trial} failed")
                pull_b = _pull_diags(client, bc0)
                push_b = client.diagnostics.get(bc0, [])
                _assert(
                    len(pull_b) == 0 and len(push_b) == 0,
                    f"burst trial {trial} M(err)->P->M(valid 2085L) expected 0 diags, pull={len(pull_b)} push={len(push_b)} pull_sample={pull_b[:2]!r}",
                )
            client.notify(
                "notebookDocument/didClose",
                {"notebookDocument": {"uri": burst_nb}, "cellTextDocuments": [{"uri": bc0}]},
            )
        finally:
            rc = client.shutdown()
            _assert(rc == 0, f"expected clean exit 0, got {rc}")
    print("[PASS] test_wave4_r5_phase_b_reopen_and_save")


import atexit  # noqa: E402
import re  # noqa: E402
import select  # noqa: E402
import shutil  # noqa: E402
import threading  # noqa: E402
from typing import Any  # noqa: E402


_SOTA_LEGACY_CAP_KEYS = [
    "codeActionProvider",
    "completionProvider",
    "definitionProvider",
    "diagnosticProvider",
    "documentHighlightProvider",
    "documentSymbolProvider",
    "foldingRangeProvider",
    "hoverProvider",
    "implementationProvider",
    "inlayHintProvider",
    "notebookDocumentSync",
    "positionEncoding",
    "referencesProvider",
    "renameProvider",
    "selectionRangeProvider",
    "semanticTokensProvider",
    "signatureHelpProvider",
    "textDocumentSync",
]

_SOTA_MODERN_CAP_KEYS = [
    "callHierarchyProvider",
    "codeActionProvider",
    "codeLensProvider",
    "completionProvider",
    "definitionProvider",
    "diagnosticProvider",
    "documentFormattingProvider",
    "documentHighlightProvider",
    "documentLinkProvider",
    "documentOnTypeFormattingProvider",
    "documentRangeFormattingProvider",
    "documentSymbolProvider",
    "foldingRangeProvider",
    "hoverProvider",
    "implementationProvider",
    "inlayHintProvider",
    "linkedEditingRangeProvider",
    "notebookDocumentSync",
    "positionEncoding",
    "referencesProvider",
    "renameProvider",
    "selectionRangeProvider",
    "semanticTokensProvider",
    "signatureHelpProvider",
    "textDocumentSync",
    "typeDefinitionProvider",
    "typeHierarchyProvider",
    "workspace",
    "workspaceSymbolProvider",
]

_SOTA_REQUIRED_WATCH_GLOBS = {
    "**/*.mojo",
    "**/*.🔥",
    "**/mo-lsp.json",
    "**/.mo-lsp.json",
    "**/pixi.toml",
    "**/mojoproject.toml",
}

_SOTA_EXPECTED_CODE_ACTION_KINDS = {
    "quickfix",
    "refactor",
    "refactor.extract",
    "refactor.rewrite",
    "source.organizeImports",
    "source.fixAll",
}

_SOTA_LINE_RE = re.compile(r"[^\r\n]*(?:\r\n|\n|\r)")


def _sota_is_response(msg: dict[str, Any]) -> bool:
    return "id" in msg and ("method" not in msg or msg.get("method") is None)


class _SotaLspClient(LspClient):
    """Extended LSP 3.17 test client with atomic framing, EOF tracking, and event logs."""

    def __init__(
        self,
        name: str,
        cmd: list[str],
        env: dict[str, str],
        cwd: Path,
        auto_reply_server_requests: bool = True,
    ):
        super().__init__(name, cmd, env, cwd)
        self.auto_reply_server_requests = auto_reply_server_requests
        self.server_requests: list[dict[str, Any]] = []
        self.progress_events: list[dict[str, Any]] = []
        self.diag_events: list[tuple[str, list[dict[str, Any]]]] = []
        self._responses: dict[Any, dict[str, Any]] = {}
        self._eof = False
        self._pipes_closed = False
        self._stdout_drain_thread: threading.Thread | None = None
        self._stdout_drain_bytes = 0
        self.last_exit_elapsed: float | None = None

    def _read_chunk(self, deadline: float) -> bool:
        if self._eof:
            return False
        rem = deadline - time.monotonic()
        if rem <= 0:
            return False
        try:
            readable, _, _ = select.select([self._stdout_fd], [], [], rem)
        except (OSError, ValueError):
            self._eof = True
            return False
        if not readable:
            return False
        try:
            chunk = os.read(self._stdout_fd, 65536)
        except OSError:
            self._eof = True
            return False
        if not chunk:
            self._eof = True
            return False
        self._buf += chunk
        return True

    def _record_message(self, msg: dict[str, Any]) -> dict[str, Any]:
        method = msg.get("method")
        if method == "textDocument/publishDiagnostics":
            params = msg.get("params") or {}
            uri = params.get("uri")
            if isinstance(uri, str):
                diags = list(params.get("diagnostics") or [])
                self.diagnostics[uri] = diags
                self.diag_events.append((uri, list(diags)))
        elif method == "$/progress":
            params = msg.get("params")
            self.progress_events.append(params if isinstance(params, dict) else {})
        if isinstance(method, str) and "id" in msg and msg["id"] is not None:
            self.server_requests.append(msg)
            if self.auto_reply_server_requests:
                try:
                    self.send({"jsonrpc": "2.0", "id": msg["id"], "result": None})
                except (BrokenPipeError, OSError, ValueError):
                    pass
        return msg

    def read_message(self, timeout: float) -> dict[str, Any] | None:
        # Atomic Content-Length framing: never consume header from self._buf
        # until the complete body has arrived.
        deadline = time.monotonic() + max(0.0, timeout)
        while True:
            sep_idx = self._buf.find(b"\r\n\r\n")
            if sep_idx >= 0:
                hdr = self._buf[:sep_idx]
                rest_start = sep_idx + 4
                content_len: int | None = None
                for line in hdr.decode("ascii", errors="replace").split("\r\n"):
                    if line.lower().startswith("content-length:"):
                        try:
                            content_len = int(line.split(":", 1)[1].strip())
                        except ValueError:
                            content_len = None
                        break
                if content_len is None or content_len < 0:
                    self._buf = self._buf[rest_start:]
                    return None
                if len(self._buf) - rest_start >= content_len:
                    body = self._buf[rest_start : rest_start + content_len]
                    self._buf = self._buf[rest_start + content_len :]
                    msg = json.loads(body.decode("utf-8"))
                    return self._record_message(msg)
            if self._eof:
                return None
            if not self._read_chunk(deadline):
                return None

    def send_request_async(self, method: str, params: Any) -> int:
        rid = self._next_id
        self._next_id += 1
        self.send({"jsonrpc": "2.0", "id": rid, "method": method, "params": params})
        return rid

    def wait_response(self, rid: int, timeout: float = 10.0) -> dict[str, Any]:
        if rid in self._responses:
            return self._responses.pop(rid)
        deadline = time.monotonic() + max(0.0, timeout)
        first = True
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0 and not (first or b"\r\n\r\n" in self._buf):
                if self._eof or self.proc.poll() is not None:
                    return {"_error": f"eof(rc={self.proc.poll()})", "id": rid}
                return {"_error": "timeout", "id": rid}
            first = False
            msg = self.read_message(max(0.0, rem))
            if msg is None:
                rc = self.proc.poll()
                if self._eof or rc is not None:
                    return {"_error": f"eof(rc={rc})", "id": rid}
                if deadline - time.monotonic() <= 0:
                    return {"_error": "timeout", "id": rid}
                continue
            if _sota_is_response(msg):
                if msg["id"] == rid:
                    return msg
                self._responses[msg["id"]] = msg

    def request(self, method: str, params: Any, timeout: float = 10.0) -> dict[str, Any]:
        rid = self.send_request_async(method, params)
        resp = self.wait_response(rid, timeout=timeout)
        if "_error" in resp:
            resp["method"] = method
        return resp

    def drain_events(self, duration: float = 0.25) -> None:
        deadline = time.monotonic() + max(0.0, duration)
        while not self._eof:
            rem = deadline - time.monotonic()
            if rem <= 0:
                break
            msg = self.read_message(rem)
            if msg is None:
                if self._eof or self.proc.poll() is not None:
                    break
                continue
            if _sota_is_response(msg):
                self._responses[msg["id"]] = msg

    def wait_for_server_request(
        self, method: str, timeout: float = 3.0, after_index: int = 0
    ) -> dict[str, Any] | None:
        for req in self.server_requests[after_index:]:
            if req.get("method") == method:
                return req
        deadline = time.monotonic() + max(0.0, timeout)
        while not self._eof:
            rem = deadline - time.monotonic()
            if rem <= 0:
                break
            msg = self.read_message(rem)
            if msg is None:
                if self._eof or self.proc.poll() is not None:
                    break
                continue
            if _sota_is_response(msg):
                self._responses[msg["id"]] = msg
            if (
                msg.get("method") == method
                and "id" in msg
                and msg["id"] is not None
                and len(self.server_requests) > after_index
            ):
                return msg
        return None

    def initialize_custom(
        self,
        params: dict[str, Any],
        timeout: float = 25.0,
        send_initialized: bool = True,
    ) -> dict[str, Any]:
        resp = self.request("initialize", params, timeout=timeout)
        res = resp.get("result")
        if isinstance(res, dict):
            self.capabilities = dict(res.get("capabilities") or {})
        if send_initialized and "error" not in resp and "_error" not in resp:
            self.notify("initialized", {})
        return resp

    def start_stdout_drain(self) -> threading.Thread:
        """Drain stdout in background so large responses cannot deadlock `write(stdout)` during exit."""
        if self._stdout_drain_thread is not None:
            return self._stdout_drain_thread

        def _drain() -> None:
            while not self._eof:
                try:
                    chunk = os.read(self._stdout_fd, 65536)
                except (OSError, ValueError):
                    self._eof = True
                    return
                if not chunk:
                    self._eof = True
                    return
                self._stdout_drain_bytes += len(chunk)

        t = threading.Thread(target=_drain, daemon=True)
        self._stdout_drain_thread = t
        t.start()
        return t

    def send_raw_exit(self) -> None:
        try:
            self.notify("exit", None)
        except (BrokenPipeError, OSError, ValueError):
            pass

    def _close_pipes(self) -> None:
        if self._pipes_closed:
            return
        self._pipes_closed = True
        self._eof = True
        if self._stdout_drain_thread is not None:
            self._stdout_drain_thread.join(timeout=0.5)
        self._err_thread.join(timeout=0.5)
        pipes: list[Any] = [self.proc.stdin]
        if self._stdout_drain_thread is None or not self._stdout_drain_thread.is_alive():
            pipes.append(self.proc.stdout)
        if not self._err_thread.is_alive():
            pipes.append(self.proc.stderr)
        for pipe in pipes:
            if pipe is not None:
                try:
                    pipe.close()
                except (OSError, ValueError):
                    pass

    def wait_exit(self, timeout: float = 5.0) -> int | None:
        t0 = time.monotonic()
        try:
            rc = self.proc.wait(timeout=timeout)
            self.last_exit_elapsed = time.monotonic() - t0
            self._close_pipes()
            return rc
        except subprocess.TimeoutExpired:
            self.last_exit_elapsed = time.monotonic() - t0
            self.proc.kill()
            try:
                self.proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                pass
            self._close_pipes()
            return None

    def shutdown(self) -> int:
        rc = self.proc.poll()
        if rc is not None:
            self._close_pipes()
            return rc
        if self._stdout_drain_thread is not None and self._stdout_drain_thread.is_alive():
            self.send_raw_exit()
            try:
                rc = self.proc.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                try:
                    rc = self.proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    rc = -9
            self._close_pipes()
            return rc
        try:
            resp = self.request("shutdown", None, timeout=5.0)
            if isinstance(resp, dict) and str(resp.get("_error") or "").startswith("eof"):
                try:
                    rc = self.proc.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    try:
                        rc = self.proc.wait(timeout=2.0)
                    except subprocess.TimeoutExpired:
                        rc = -9
                self._close_pipes()
                return rc
            try:
                self.notify("exit", None)
            except (BrokenPipeError, OSError, ValueError):
                pass
            rc = self.proc.wait(timeout=3.0)
            self._close_pipes()
            return rc
        except subprocess.TimeoutExpired:
            self.proc.kill()
            try:
                rc = self.proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                rc = -9
            self._close_pipes()
            return rc
        except (BrokenPipeError, OSError, ValueError):
            try:
                rc = self.proc.wait(timeout=1.0)
                self._close_pipes()
                return rc
            except subprocess.TimeoutExpired:
                self.proc.kill()
                try:
                    rc = self.proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    rc = -9
                self._close_pipes()
                return rc
        except Exception:
            try:
                rc = self.proc.wait(timeout=1.0)
                self._close_pipes()
                return rc
            except subprocess.TimeoutExpired:
                self.proc.kill()
                try:
                    rc = self.proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    rc = -9
                self._close_pipes()
                return rc


def _sota_copy_isolated_bin(dest_dir: Path) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    dst = dest_dir / DEFAULT_V4_BIN.name
    shutil.copy2(DEFAULT_V4_BIN, dst)
    os.chmod(dst, os.stat(dst).st_mode | 0o111)
    return dst


def _sota_scrub_mojo_env(base_env: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ if base_env is None else base_env)
    env.pop("CONDA_PREFIX", None)
    env.pop("MODULAR_HOME", None)
    repo_pixi_bin = str((REPO_ROOT / ".pixi" / "envs" / "default" / "bin").resolve())
    kept: list[str] = []
    for entry in env.get("PATH", "").split(os.pathsep):
        if not entry:
            continue
        try:
            resolved = str(Path(entry).resolve())
        except OSError:
            resolved = entry
        if resolved == repo_pixi_bin:
            continue
        if (Path(entry) / "mojo").exists():
            continue
        kept.append(entry)
    env["PATH"] = os.pathsep.join(kept)
    return env


def _sota_modern_client_caps() -> dict[str, Any]:
    return {
        "general": {"positionEncodings": ["utf-16"]},
        "window": {"workDoneProgress": True},
        "textDocument": {
            "hover": {"contentFormat": ["markdown", "plaintext"]},
            "completion": {
                "completionItem": {
                    "snippetSupport": True,
                    "labelDetailsSupport": True,
                    "tagSupport": {"valueSet": [1]},
                    "commitCharactersSupport": True,
                }
            },
            "signatureHelp": {
                "signatureInformation": {
                    "parameterInformation": {"labelOffsetSupport": True}
                }
            },
            "definition": {},
            "typeDefinition": {},
            "implementation": {},
            "references": {},
            "rename": {"prepareSupport": True},
            "documentSymbol": {},
            "callHierarchy": {},
            "typeHierarchy": {},
            "codeLens": {},
            "documentLink": {},
            "linkedEditingRange": {},
            "formatting": {},
            "rangeFormatting": {},
            "onTypeFormatting": {},
            "inlayHint": {
                "resolveSupport": {"properties": ["label.tooltip", "label.location"]}
            },
            "codeAction": {
                "resolveSupport": {"properties": ["edit"]},
                "codeActionLiteralSupport": {
                    "codeActionKind": {
                        "valueSet": sorted(_SOTA_EXPECTED_CODE_ACTION_KINDS)
                    }
                },
            },
            "diagnostic": {},
            "publishDiagnostics": {"tagSupport": {"valueSet": [1, 2]}},
        },
        "workspace": {
            "symbol": {},
            "workspaceFolders": True,
            "configuration": True,
            "didChangeWatchedFiles": {"dynamicRegistration": True},
            "inlayHint": {"refreshSupport": True},
            "codeLens": {"refreshSupport": True},
            "semanticTokens": {"refreshSupport": True},
            "diagnostics": {"refreshSupport": True},
        },
    }


def _sota_modern_init_params(
    root_uri: str | None = None,
    workspace_folders: list[dict[str, str]] | None = None,
    init_options: dict[str, Any] | None = None,
    caps: dict[str, Any] | None = None,
) -> dict[str, Any]:
    params: dict[str, Any] = {
        "processId": os.getpid(),
        "clientInfo": {"name": "mo-lsp-e2e", "version": "1.0.0"},
        "capabilities": _sota_modern_client_caps() if caps is None else caps,
    }
    if root_uri is not None:
        params["rootUri"] = root_uri
    if workspace_folders is not None:
        params["workspaceFolders"] = workspace_folders
    if init_options is not None:
        params["initializationOptions"] = init_options
    return params


_SOTA_SHARED_CACHE_TD: tempfile.TemporaryDirectory[str] | None = None


def _sota_shared_cache_dir() -> Path:
    global _SOTA_SHARED_CACHE_TD
    if _SOTA_SHARED_CACHE_TD is None:
        _SOTA_SHARED_CACHE_TD = tempfile.TemporaryDirectory(prefix="mo_lsp_shared_cache_")
        atexit.register(_SOTA_SHARED_CACHE_TD.cleanup)
    return Path(_SOTA_SHARED_CACHE_TD.name)


def _sota_has_repo_std_mojoc() -> bool:
    return (REPO_ROOT / ".pixi" / "envs" / "default" / "lib" / "mojo" / "std.mojoc").is_file()


def _sota_link_std_mojoc(ws: Path) -> bool:
    src_std = REPO_ROOT / ".pixi" / "envs" / "default" / "lib" / "mojo" / "std.mojoc"
    if not src_std.is_file():
        return False
    dst_dir = ws / ".pixi" / "envs" / "default" / "lib" / "mojo"
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / "std.mojoc"
    if not dst.exists() and not dst.is_symlink():
        dst.symlink_to(src_std)
    return True


def _sota_first_or_fail(items: list[dict[str, Any]], predicate: Any, msg: str) -> dict[str, Any]:
    for it in items:
        if predicate(it):
            return it
    raise AssertionError(msg)


def _sota_contains_uri_prefix(obj: Any, prefix: str) -> bool:
    if isinstance(obj, str):
        return obj.startswith(prefix)
    if isinstance(obj, dict):
        return any(
            _sota_contains_uri_prefix(k, prefix) or _sota_contains_uri_prefix(v, prefix)
            for k, v in obj.items()
        )
    if isinstance(obj, list):
        return any(_sota_contains_uri_prefix(v, prefix) for v in obj)
    return False


def _sota_split_lines_keepends(text: str) -> list[str]:
    if not text:
        return []
    lines = _SOTA_LINE_RE.findall(text)
    consumed = sum(len(x) for x in lines)
    if consumed < len(text):
        lines.append(text[consumed:])
    return lines


def _sota_utf16_len(s: str) -> int:
    return len(s.encode("utf-16-le")) // 2


def _sota_utf16_slice(s: str, start_u16: int, end_u16: int) -> str:
    raw = s.encode("utf-16-le")
    _assert(
        0 <= start_u16 <= end_u16 <= len(raw) // 2,
        f"UTF-16 range [{start_u16}, {end_u16}] out of bounds for len={len(raw) // 2}: {s!r}",
    )
    return raw[start_u16 * 2 : end_u16 * 2].decode("utf-16-le")


def _sota_offset_to_pos_u16(text: str, offset: int) -> dict[str, int]:
    lines = _sota_split_lines_keepends(text)
    cur = 0
    for ln, raw_line in enumerate(lines):
        nxt = cur + len(raw_line)
        if offset < nxt or (ln == len(lines) - 1 and offset <= nxt):
            if offset == nxt and raw_line.endswith(("\r\n", "\n", "\r")):
                return {"line": ln + 1, "character": 0}
            col_str = raw_line[: offset - cur].rstrip("\r\n")
            return {"line": ln, "character": _sota_utf16_len(col_str)}
        cur = nxt
    return {"line": len(lines), "character": 0}


def _sota_pos_after_u16(
    text: str, needle: str, occurrence: int = 0, start_line: int = 0
) -> dict[str, int]:
    lines = _sota_split_lines_keepends(text)
    start = 0
    if start_line > 0:
        _assert(start_line <= len(lines), f"start_line {start_line} out of range")
        start = sum(len(x) for x in lines[:start_line])
    idx = -1
    search_from = start
    for _ in range(occurrence + 1):
        idx = text.find(needle, search_from)
        if idx < 0:
            raise ValueError(f"needle {needle!r} (occ {occurrence}, start_line {start_line}) not found")
        search_from = idx + 1
    return _sota_offset_to_pos_u16(text, idx + len(needle))


def _sota_pos_to_offset_u16(text: str, pos: dict[str, Any]) -> int:
    lines = _sota_split_lines_keepends(text)
    ln = int(pos.get("line", 0))
    col_u16 = int(pos.get("character", 0))
    _assert(ln >= 0 and col_u16 >= 0, f"negative LSP position: {pos}")
    if ln >= len(lines):
        return len(text)
    offset = sum(len(x) for x in lines[:ln])
    raw_line = lines[ln]
    content = raw_line.rstrip("\r\n")
    enc = content.encode("utf-16-le")
    byte_off = min(len(enc), col_u16 * 2)
    return offset + len(enc[:byte_off].decode("utf-16-le"))


def _sota_apply_text_edits(text: str, edits: list[dict[str, Any]]) -> str:
    spans: list[tuple[int, int, int, str]] = []
    for idx, ed in enumerate(edits):
        rng = ed.get("range") or {}
        st = _sota_pos_to_offset_u16(text, rng.get("start") or {})
        en = _sota_pos_to_offset_u16(text, rng.get("end") or {})
        _assert(st <= en, f"inverted TextEdit range: {ed}")
        spans.append((st, en, idx, str(ed.get("newText", ""))))
    spans.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
    for i in range(1, len(spans)):
        prev_st = spans[i - 1][0]
        cur_en = spans[i][1]
        _assert(
            cur_en <= prev_st,
            f"overlapping TextEdits detected: {spans[i]} vs {spans[i - 1]}",
        )
    out = text
    for st, en, _, new_text in spans:
        out = out[:st] + new_text + out[en:]
    return out


def _sota_apply_completion_item(
    text: str, item: dict[str, Any], cursor_pos: dict[str, Any] | None = None
) -> str:
    add_edits: list[dict[str, Any]] = []
    if isinstance(item.get("additionalTextEdits"), list):
        add_edits.extend(item["additionalTextEdits"])
    te = item.get("textEdit")
    if isinstance(te, dict):
        edits = list(add_edits)
        if isinstance(te.get("range"), dict):
            edits.append(te)
        elif isinstance(te.get("replace"), dict) or isinstance(te.get("insert"), dict):
            te_rng = te.get("replace") if isinstance(te.get("replace"), dict) else te.get("insert")
            edits.append({"range": te_rng, "newText": str(te.get("newText", ""))})
        else:
            raise AssertionError(f"malformed completion textEdit: {te}")
        return _sota_apply_text_edits(text, edits)

    insert_text = item.get("insertText")
    if isinstance(insert_text, str) and insert_text:
        out = _sota_apply_text_edits(text, add_edits)
        if cursor_pos is None:
            return out + insert_text
        cursor_off = _sota_pos_to_offset_u16(text, cursor_pos)
        shift = 0
        deleted_or_ws_at_cursor = False
        replaced_at_cursor = False
        for ed in add_edits:
            rng = ed.get("range") or {}
            st = _sota_pos_to_offset_u16(text, rng.get("start") or {})
            en = _sota_pos_to_offset_u16(text, rng.get("end") or {})
            new_t = str(ed.get("newText", ""))
            if st <= cursor_off <= en and en > st:
                if new_t.strip() == "":
                    deleted_or_ws_at_cursor = True
                else:
                    replaced_at_cursor = True
            if en <= cursor_off:
                shift += len(new_t) - (en - st)
            elif st < cursor_off < en:
                shift += (st + len(new_t)) - cursor_off
        adj_off = max(0, min(len(out), cursor_off + shift))
        if replaced_at_cursor:
            return out
        if deleted_or_ws_at_cursor:
            return out[:adj_off] + insert_text + out[adj_off:]
        m_prefix = re.search(r"[A-Za-z0-9_]+$", out[:adj_off])
        rep_start = m_prefix.start() if m_prefix else adj_off
        return out[:rep_start] + insert_text + out[adj_off:]

    return _sota_apply_text_edits(text, add_edits)


def _sota_completion_items(resp: dict[str, Any]) -> list[dict[str, Any]]:
    res = resp.get("result")
    if isinstance(res, dict):
        items = res.get("items") or []
    elif isinstance(res, list):
        items = res
    else:
        items = []
    return [it for it in items if isinstance(it, dict)]


def _sota_push_diags_for_uri(
    client: _SotaLspClient, uri: str, timeout: float = 5.0, after_index: int = 0
) -> list[dict[str, Any]]:
    for u, diags in reversed(client.diag_events[after_index:]):
        if u == uri:
            return diags
    deadline = time.monotonic() + max(0.0, timeout)
    while not client._eof:
        rem = deadline - time.monotonic()
        if rem <= 0:
            break
        msg = client.read_message(rem)
        if msg is None:
            if client._eof or client.proc.poll() is not None:
                break
            continue
        if _sota_is_response(msg):
            client._responses[msg["id"]] = msg
        if (
            msg.get("method") == "textDocument/publishDiagnostics"
            and (msg.get("params") or {}).get("uri") == uri
        ):
            for u, diags in reversed(client.diag_events[after_index:]):
                if u == uri:
                    return diags
    return client.diagnostics.get(uri, [])


def _sota_open_doc(
    client: _SotaLspClient, uri: str, text: str, version: int = 1
) -> None:
    client.notify(
        "textDocument/didOpen",
        {
            "textDocument": {
                "uri": uri,
                "languageId": "mojo",
                "version": version,
                "text": text,
            }
        },
    )


def _sota_change_doc_full(
    client: _SotaLspClient, uri: str, text: str, version: int
) -> None:
    client.notify(
        "textDocument/didChange",
        {
            "textDocument": {"uri": uri, "version": version},
            "contentChanges": [{"text": text}],
        },
    )


def _sota_sync(client: _SotaLspClient, timeout: float = 20.0) -> None:
    resp = client.request("$/sync", {}, timeout=timeout)
    _assert(
        "error" not in resp and "_error" not in resp and resp.get("result", "bad") is None,
        f"$/sync failed: {resp}",
    )


def _sota_collect_watch_globs(server_reqs: list[dict[str, Any]]) -> set[str]:
    globs: set[str] = set()
    for req in server_reqs:
        if req.get("method") != "client/registerCapability":
            continue
        params = req.get("params") or {}
        for reg in params.get("registrations") or []:
            if reg.get("method") != "workspace/didChangeWatchedFiles":
                continue
            opts = reg.get("registerOptions") or {}
            for w in opts.get("watchers") or []:
                pat = w.get("globPattern")
                if isinstance(pat, str):
                    globs.add(pat)
                elif isinstance(pat, dict) and isinstance(pat.get("pattern"), str):
                    globs.add(pat["pattern"])
    return globs


def _sota_workspace_edit_all_edits(
    we: dict[str, Any] | None,
) -> list[tuple[str, dict[str, Any]]]:
    if not isinstance(we, dict):
        return []
    out: list[tuple[str, dict[str, Any]]] = []
    changes = we.get("changes")
    if isinstance(changes, dict):
        for uri, eds in changes.items():
            if isinstance(eds, list):
                for ed in eds:
                    if isinstance(ed, dict):
                        out.append((str(uri), ed))
    doc_changes = we.get("documentChanges")
    if isinstance(doc_changes, list):
        for dc in doc_changes:
            if not isinstance(dc, dict):
                continue
            uri = str(((dc.get("textDocument") or {}).get("uri")) or "")
            eds = dc.get("edits")
            if uri and isinstance(eds, list):
                for ed in eds:
                    if isinstance(ed, dict):
                        out.append((uri, ed))
    return out


def _sota_hint_label_text(hint: dict[str, Any]) -> str:
    lbl = hint.get("label")
    if isinstance(lbl, str):
        return lbl
    if isinstance(lbl, list):
        return "".join(str(p.get("value") or "") for p in lbl if isinstance(p, dict))
    return ""


def _sota_assert_valid_progress(
    progress_events: list[dict[str, Any]],
    *,
    require_non_empty: bool = False,
    created_tokens: Any = None,
    require_all_created: bool | None = None,
) -> None:
    if require_non_empty:
        _assert(len(progress_events) > 0, "expected non-empty $/progress events")
    created_keys: set[tuple[type, str | int]] | None = None
    if created_tokens is not None:
        created_keys = set()
        for ctok in created_tokens:
            _assert(
                isinstance(ctok, (str, int)) and not isinstance(ctok, bool),
                f"window/workDoneProgress/create token must be str or int: {ctok!r}",
            )
            if isinstance(ctok, str):
                _assert(len(ctok) > 0, f"window/workDoneProgress/create token must be non-empty string: {ctok!r}")
            created_keys.add((type(ctok), ctok))
    check_all_created = (created_keys is not None) if require_all_created is None else require_all_created
    state: dict[tuple[type, str | int], str] = {}
    for ev in progress_events:
        _assert(isinstance(ev, dict), f"$/progress event must be object: {ev!r}")
        tok = ev.get("token")
        _assert(
            isinstance(tok, (str, int)) and not isinstance(tok, bool),
            f"$/progress token must be str or int: {ev!r}",
        )
        if isinstance(tok, str):
            _assert(len(tok) > 0, f"$/progress token must be non-empty string: {ev!r}")
        tkey: tuple[type, str | int] = (type(tok), tok)
        if created_keys is not None:
            _assert(
                tkey in created_keys,
                f"$/progress token {tok!r} was not created via window/workDoneProgress/create ({created_tokens})",
            )
        val = ev.get("value")
        _assert(isinstance(val, dict), f"$/progress value must be object: {ev!r}")
        kind = val.get("kind")
        _assert(kind in {"begin", "report", "end"}, f"invalid $/progress kind: {ev!r}")
        if "percentage" in val and val["percentage"] is not None:
            pct = val["percentage"]
            _assert(
                isinstance(pct, int)
                and not isinstance(pct, bool)
                and 0 <= pct <= 100,
                f"$/progress percentage must be int in [0, 100]: {ev!r}",
            )
        if kind == "begin":
            _assert(
                isinstance(val.get("title"), str) and len(val["title"]) > 0,
                f"$/progress begin missing title: {ev!r}",
            )
            _assert(
                tkey not in state,
                f"duplicate or out-of-order $/progress begin for token {tok!r} (state={state.get(tkey)!r}): {ev!r}",
            )
            state[tkey] = "active"
        elif kind == "report":
            _assert(
                state.get(tkey) == "active",
                f"orphan or post-end $/progress report for token {tok!r} (state={state.get(tkey)!r}): {ev!r}",
            )
        elif kind == "end":
            _assert(
                state.get(tkey) == "active",
                f"orphan or duplicate $/progress end for token {tok!r} (state={state.get(tkey)!r}): {ev!r}",
            )
            state[tkey] = "ended"
    unclosed = [t for (_, t), s in state.items() if s == "active"]
    _assert(
        not unclosed,
        f"unclosed $/progress tokens (begin without end): {unclosed}",
    )
    if check_all_created and created_keys is not None:
        unused = [t for (tp, t) in created_keys if (tp, t) not in state]
        _assert(
            not unused,
            f"unused window/workDoneProgress/create tokens (never emitted $/progress): {unused}",
        )


def test_sota_cli_and_doctor() -> None:
    # 1. --help alignment and new CLI flags
    help_proc = subprocess.run(
        [str(DEFAULT_V4_BIN), "--help"],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=15,
    )
    _assert(help_proc.returncode == 0, f"--help failed rc={help_proc.returncode}: {help_proc.stderr}")
    help_txt = help_proc.stdout + "\n" + help_proc.stderr
    _assert(
        any(line.startswith("  --disable-prebuilt-packages") for line in help_txt.splitlines()),
        f"--help missing 2-space aligned '  --disable-prebuilt-packages':\n{help_txt}",
    )
    for flag in ("--stdio", "--compat-upstream", "--log-level", "--doctor"):
        _assert(flag in help_txt, f"--help missing {flag}:\n{help_txt}")

    # 2. --stdio, --compat-upstream, --extended-capabilities, and --log-level valid/invalid
    stderr_sizes: dict[str, int] = {}
    for args in (
        ["--stdio", "--disable-prebuilt-packages"],
        ["--compat-upstream", "--disable-prebuilt-packages"],
        ["--extended-capabilities", "--disable-prebuilt-packages"],
        ["--log-level", "error", "--disable-prebuilt-packages"],
        ["--log-level", "warn", "--disable-prebuilt-packages"],
        ["--log-level", "info", "--disable-prebuilt-packages"],
        ["--log-level", "debug", "--disable-prebuilt-packages"],
    ):
        client = _SotaLspClient("mo-lsp", [str(DEFAULT_V4_BIN), *args], os.environ.copy(), REPO_ROOT)
        try:
            init = client.initialize_custom({}, timeout=20.0)
            _assert("error" not in init and "_error" not in init, f"init failed for {args}: {init}")
            _sota_sync(client)
        finally:
            rc = client.shutdown()
            _assert(rc == 0, f"expected clean exit 0 for {args}, got {rc}")
        if args[0] == "--log-level":
            stderr_sizes[args[1]] = len("\n".join(client.stderr_lines).encode("utf-8"))

    _assert(
        stderr_sizes["debug"] > stderr_sizes["error"],
        f"--log-level debug stderr ({stderr_sizes['debug']}B) must exceed error stderr ({stderr_sizes['error']}B)",
    )

    bad_lvl = subprocess.run(
        [str(DEFAULT_V4_BIN), "--log-level", "invalid_level"],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=10,
    )
    _assert(
        bad_lvl.returncode != 0,
        f"--log-level invalid_level must exit nonzero, got rc=0 stdout={bad_lvl.stdout!r}",
    )

    # 3. --doctor [dir] and --doctor [dir] --json (isolated binary copy, cwd="/", scrubbed PATH/env)
    with tempfile.TemporaryDirectory(prefix="mo_lsp_doctor_") as td:
        ws = Path(td) / "proj"
        cache_dir = Path(td) / "cache"
        iso_bin = _sota_copy_isolated_bin(Path(td) / "iso_bin")
        ws_src = ws / "src"
        ws_pkgs = ws / "packages"
        ws_src.mkdir(parents=True)
        ws_pkgs.mkdir(parents=True)
        (ws / "mo-lsp.json").write_text('{"codeLens":{"enabled":true}}\n', encoding="utf-8")
        has_std = _sota_link_std_mojoc(ws)
        env = _sota_scrub_mojo_env()
        expected_rc = 0 if has_std else 1
        expected_keys = {
            "capabilityProfile",
            "configFile",
            "healthy",
            "includeRoots",
            "moimgCachePath",
            "moimgCacheState",
            "moimgMmapUs",
            "mojoPath",
            "stdMojoc",
            "version",
            "workspace",
        }

        doc_txt = subprocess.run(
            [str(iso_bin), "--cache-dir", str(cache_dir), "--doctor", str(ws)],
            cwd="/",
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=30,
        )
        _assert(
            doc_txt.returncode == expected_rc,
            f"--doctor expected rc={expected_rc} (has_std={has_std}), got rc={doc_txt.returncode}: "
            f"stdout={doc_txt.stdout!r} stderr={doc_txt.stderr!r}",
        )
        out_lower = doc_txt.stdout.lower()
        for expected_tok in ("version", "std.mojoc", ".moimg", "include roots", "mo-lsp.json"):
            _assert(
                expected_tok in out_lower,
                f"--doctor stdout missing {expected_tok!r}:\n{doc_txt.stdout}",
            )
        _assert(
            os.path.normpath(str(ws_src)) in doc_txt.stdout
            and os.path.normpath(str(ws_pkgs)) in doc_txt.stdout,
            f"--doctor stdout missing src/packages roots:\n{doc_txt.stdout}",
        )
        _assert(
            ("healthy" if has_std else "unhealthy") in out_lower,
            f"--doctor stdout missing expected health status:\n{doc_txt.stdout}",
        )

        doc_json_proc = subprocess.run(
            [str(iso_bin), "--cache-dir", str(cache_dir), "--doctor", str(ws), "--json"],
            cwd="/",
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=30,
        )
        _assert(
            doc_json_proc.returncode == expected_rc,
            f"--doctor --json expected rc={expected_rc} (has_std={has_std}), got rc={doc_json_proc.returncode}: "
            f"stdout={doc_json_proc.stdout!r} stderr={doc_json_proc.stderr!r}",
        )
        data = json.loads(doc_json_proc.stdout)
        _assert(isinstance(data, dict), f"--doctor --json must return dict: {data!r}")
        _assert(
            expected_keys.issubset(data.keys()),
            f"--doctor --json missing expected keys; missing={sorted(expected_keys - set(data.keys()))} got={sorted(data.keys())}",
        )
        _assert(data["healthy"] is has_std, f"--doctor --json healthy={data['healthy']!r} expected {has_std}")
        _assert(
            isinstance(data["version"], str) and len(data["version"].strip()) > 0,
            f"--doctor --json invalid version: {data['version']!r}",
        )
        _assert(
            os.path.normpath(str(data["workspace"])) == os.path.normpath(str(ws)),
            f"--doctor --json workspace mismatch: {data['workspace']!r} vs {str(ws)!r}",
        )
        if has_std:
            _assert(
                isinstance(data["stdMojoc"], str)
                and str(ws) in data["stdMojoc"]
                and "std.mojoc" in data["stdMojoc"],
                f"--doctor --json stdMojoc must resolve inside workspace {ws}: {data['stdMojoc']!r}",
            )
            _assert(
                isinstance(data["moimgCachePath"], str)
                and str(cache_dir) in data["moimgCachePath"]
                and data["moimgCachePath"].endswith(".moimg"),
                f"--doctor --json moimgCachePath unexpected: {data['moimgCachePath']!r}",
            )
            _assert(
                data["moimgCacheState"] == "miss",
                f"--doctor --json expected 'miss' on fresh empty cache_dir, got {data['moimgCacheState']!r}",
            )
        else:
            _assert(
                data["stdMojoc"] is None and data["moimgCacheState"] == "unavailable",
                f"--doctor --json expected unavailable without std.mojoc: {data!r}",
            )
        _assert(
            isinstance(data["moimgMmapUs"], int)
            and not isinstance(data["moimgMmapUs"], bool)
            and data["moimgMmapUs"] >= 0,
            f"--doctor --json invalid moimgMmapUs: {data['moimgMmapUs']!r}",
        )
        _assert(
            data["mojoPath"] is None
            or (isinstance(data["mojoPath"], str) and len(data["mojoPath"]) > 0 and "mojo" in data["mojoPath"]),
            f"--doctor --json invalid mojoPath: {data['mojoPath']!r}",
        )
        norm_roots = [os.path.normpath(str(r)) for r in (data["includeRoots"] or [])]
        _assert(
            isinstance(data["includeRoots"], list)
            and os.path.normpath(str(ws_src)) in norm_roots
            and os.path.normpath(str(ws_pkgs)) in norm_roots,
            f"--doctor --json includeRoots missing src and/or packages: {data['includeRoots']!r}",
        )
        _assert(
            isinstance(data["configFile"], str)
            and str(ws) in data["configFile"]
            and data["configFile"].endswith("mo-lsp.json"),
            f"--doctor --json configFile unexpected: {data['configFile']!r}",
        )
        _assert(
            data["capabilityProfile"] == "auto-modern",
            f"--doctor --json capabilityProfile expected 'auto-modern', got {data['capabilityProfile']!r}",
        )

        # With repo mojo CLI prepended to PATH, verify mojoPath is non-empty executable path
        repo_mojo = REPO_ROOT / ".pixi" / "envs" / "default" / "bin" / "mojo"
        if repo_mojo.is_file():
            env_with_mojo = os.environ.copy()
            existing_path = env_with_mojo.get("PATH", "")
            env_with_mojo["PATH"] = (
                str(repo_mojo.parent) + (os.pathsep + existing_path if existing_path else "")
            )
            doc_mojo = subprocess.run(
                [str(iso_bin), "--cache-dir", str(cache_dir), "--doctor", str(ws), "--json"],
                cwd="/",
                env=env_with_mojo,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=30,
            )
            _assert(doc_mojo.returncode == 0, f"--doctor with PATH mojo failed: {doc_mojo.stderr!r}")
            dm_data = json.loads(doc_mojo.stdout)
            _assert(
                isinstance(dm_data.get("mojoPath"), str)
                and len(dm_data["mojoPath"]) > 0
                and Path(dm_data["mojoPath"]).is_file()
                and os.access(dm_data["mojoPath"], os.X_OK),
                f"--doctor --json expected discovered executable mojoPath: {dm_data!r}",
            )

        # Nonexistent workspace directory must exit nonzero and report healthy=False
        missing_ws = Path(td) / "does_not_exist_dir"
        bad_doc = subprocess.run(
            [str(iso_bin), "--doctor", str(missing_ws)],
            cwd="/",
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=15,
        )
        _assert(bad_doc.returncode != 0, f"--doctor missing dir must exit nonzero: stdout={bad_doc.stdout!r}")
        bad_doc_j = subprocess.run(
            [str(iso_bin), "--doctor", str(missing_ws), "--json"],
            cwd="/",
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=15,
        )
        _assert(bad_doc_j.returncode != 0, f"--doctor missing dir --json must exit nonzero: stdout={bad_doc_j.stdout!r}")
        bad_data = json.loads(bad_doc_j.stdout)
        _assert(bad_data.get("healthy") is False, f"--doctor missing dir healthy must be False: {bad_data!r}")

        # Bare --doctor (no workspace_dir) accepts rc in (0, 1) depending on std.mojoc availability
        bare_txt = subprocess.run(
            [str(iso_bin), "--cache-dir", str(cache_dir), "--doctor"],
            cwd="/",
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=15,
        )
        _assert(
            bare_txt.returncode in (0, 1) and "mo-lsp doctor" in bare_txt.stdout.lower(),
            f"bare --doctor failed: rc={bare_txt.returncode} stdout={bare_txt.stdout!r} stderr={bare_txt.stderr!r}",
        )
        bare_json = subprocess.run(
            [str(iso_bin), "--cache-dir", str(cache_dir), "--doctor", "--json"],
            cwd="/",
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=15,
        )
        _assert(
            bare_json.returncode in (0, 1),
            f"bare --doctor --json invalid rc={bare_json.returncode}: {bare_json.stderr!r}",
        )
        bj_data = json.loads(bare_json.stdout)
        _assert(
            expected_keys.issubset(bj_data.keys()),
            f"bare --doctor --json missing keys: got={sorted(bj_data.keys())}",
        )

    print("[PASS] test_sota_cli_and_doctor")


def test_sota_capability_negotiation() -> None:
    err_src = "def broken_cap() -> Int:\n  var _i = 10\n"

    def _check_case(
        label: str,
        cli_flags: list[str],
        init_params: dict[str, Any],
        expect_modern: bool,
    ) -> dict[str, Any]:
        with tempfile.TemporaryDirectory(prefix="mo_lsp_cap_") as td:
            fp = Path(td) / "cap_err.mojo"
            fp.write_text(err_src, encoding="utf-8")
            uri = fp.as_uri()
            client = _SotaLspClient(
                "mo-lsp",
                [str(DEFAULT_V4_BIN), "--disable-prebuilt-packages", *cli_flags],
                os.environ.copy(),
                Path(td),
            )
            try:
                init = client.initialize_custom(init_params, timeout=20.0)
                _assert("error" not in init and "_error" not in init, f"{label}: init failed {init}")
                got_keys = sorted(client.capabilities.keys())
                expected_keys = _SOTA_MODERN_CAP_KEYS if expect_modern else _SOTA_LEGACY_CAP_KEYS
                _assert(
                    got_keys == expected_keys,
                    f"{label}: cap keys mismatch\n  got({len(got_keys)})={got_keys}\n  exp({len(expected_keys)})={expected_keys}",
                )
                client.diag_events.clear()
                _sota_open_doc(client, uri, err_src)
                _sota_sync(client)
                diags = _sota_push_diags_for_uri(client, uri)
                _assert(
                    len(diags) >= 1,
                    f"{label}: expected >=1 push diag for missing-return semantic error",
                )
                if expect_modern:
                    _assert(
                        any(
                            isinstance(d.get("code"), (str, int))
                            and not isinstance(d.get("code"), bool)
                            and bool(str(d.get("code")).strip())
                            for d in diags
                        ),
                        f"{label}: modern pushDiagnostics must include non-empty 'code': {diags}",
                    )
                else:
                    all_push = [
                        d for u, ds in client.diag_events if u == uri for d in ds
                    ]
                    _assert(
                        all("code" not in d for d in all_push),
                        f"{label}: legacy pushDiagnostics must omit 'code': {all_push}",
                    )
                return dict(client.capabilities)
            finally:
                rc = client.shutdown()
                _assert(rc == 0, f"{label}: expected clean exit 0, got {rc}")

    # 1. Bare {} and {"capabilities": {}} -> exact 18 legacy keys, no "code"
    legacy_caps = _check_case("bare_empty", [], {}, expect_modern=False)
    _assert(legacy_caps["codeActionProvider"] is True, f"legacy codeActionProvider: {legacy_caps['codeActionProvider']}")
    _assert(legacy_caps["inlayHintProvider"] is True, f"legacy inlayHintProvider: {legacy_caps['inlayHintProvider']}")
    _assert(
        legacy_caps["signatureHelpProvider"] == {"triggerCharacters": ["(", ","]},
        f"legacy signatureHelpProvider: {legacy_caps['signatureHelpProvider']}",
    )
    _check_case("empty_caps_obj", [], {"capabilities": {}}, expect_modern=False)

    # 2. Modern boolean caps explicitly set to False without clientInfo -> still legacy 18 keys
    _check_case(
        "modern_bools_all_false",
        [],
        {
            "capabilities": {
                "window": {"workDoneProgress": False},
                "textDocument": {
                    "completion": {
                        "completionItem": {
                            "snippetSupport": False,
                            "labelDetailsSupport": False,
                            "commitCharactersSupport": False,
                        }
                    },
                    "signatureHelp": {
                        "signatureInformation": {
                            "parameterInformation": {"labelOffsetSupport": False}
                        }
                    },
                },
                "workspace": {
                    "workspaceFolders": False,
                    "configuration": False,
                    "didChangeWatchedFiles": {"dynamicRegistration": False},
                    "inlayHint": {"refreshSupport": False},
                    "codeLens": {"refreshSupport": False},
                    "semanticTokens": {"refreshSupport": False},
                    "diagnostics": {"refreshSupport": False},
                },
            }
        },
        expect_modern=False,
    )

    # 3. --compat-upstream overrides full modern clientInfo + modern capabilities and --extended-capabilities
    _check_case(
        "compat_upstream",
        ["--compat-upstream"],
        _sota_modern_init_params(),
        expect_modern=False,
    )
    _check_case(
        "compat_overrides_extended",
        ["--compat-upstream", "--extended-capabilities"],
        _sota_modern_init_params(),
        expect_modern=False,
    )

    # 4. --extended-capabilities with bare {} -> all 29 modern keys + "code"
    _check_case("extended_caps_bare", ["--extended-capabilities"], {}, expect_modern=True)

    # 5. clientInfo-only -> all 29 modern keys + "code"
    _check_case(
        "client_info_only",
        [],
        {"clientInfo": {"name": "neovim", "version": "0.11.0"}, "capabilities": {}},
        expect_modern=True,
    )

    # 6. Modern capability-only (no clientInfo) -> all 29 modern keys + detailed shapes
    mod_caps = _check_case(
        "modern_caps_only",
        [],
        {"capabilities": _sota_modern_client_caps()},
        expect_modern=True,
    )
    _assert(
        mod_caps["workspace"] == {"workspaceFolders": {"supported": True, "changeNotifications": True}},
        f"unexpected modern workspace cap: {mod_caps['workspace']}",
    )
    ca_prov = mod_caps["codeActionProvider"]
    _assert(isinstance(ca_prov, dict), f"modern codeActionProvider must be object: {ca_prov}")
    ca_kinds = set(ca_prov.get("codeActionKinds") or [])
    _assert(
        _SOTA_EXPECTED_CODE_ACTION_KINDS.issubset(ca_kinds),
        f"missing codeActionKinds: got={ca_kinds} expected_superset_of={_SOTA_EXPECTED_CODE_ACTION_KINDS}",
    )
    ih_prov = mod_caps["inlayHintProvider"]
    _assert(isinstance(ih_prov, dict) and ih_prov.get("resolveProvider") is True, f"inlayHintProvider: {ih_prov}")
    cl_prov = mod_caps["codeLensProvider"]
    _assert(isinstance(cl_prov, dict) and cl_prov.get("resolveProvider") is True, f"codeLensProvider: {cl_prov}")
    sh_prov = mod_caps["signatureHelpProvider"]
    _assert(
        isinstance(sh_prov, dict) and sh_prov.get("retriggerCharacters") == [",", ")"],
        f"signatureHelpProvider: {sh_prov}",
    )
    ot_prov = mod_caps["documentOnTypeFormattingProvider"]
    _assert(
        isinstance(ot_prov, dict)
        and ot_prov.get("firstTriggerCharacter") == "\n"
        and ":" in (ot_prov.get("moreTriggerCharacter") or []),
        f"documentOnTypeFormattingProvider: {ot_prov}",
    )
    for bool_key in (
        "callHierarchyProvider",
        "typeHierarchyProvider",
        "typeDefinitionProvider",
        "workspaceSymbolProvider",
        "documentFormattingProvider",
        "documentRangeFormattingProvider",
        "linkedEditingRangeProvider",
    ):
        _assert(mod_caps.get(bool_key) is True, f"{bool_key} expected True, got {mod_caps.get(bool_key)!r}")
    _assert(bool(mod_caps.get("documentLinkProvider")), f"documentLinkProvider expected truthy: {mod_caps.get('documentLinkProvider')!r}")

    # 7. Single modern capability without clientInfo also activates modern profile
    _check_case(
        "single_modern_cap_only",
        [],
        {"capabilities": {"textDocument": {"completion": {"completionItem": {"snippetSupport": True}}}}},
        expect_modern=True,
    )

    print("[PASS] test_sota_capability_negotiation")


def test_sota_zero_flag_discovery_and_config() -> None:
    # 1. Global launch from "/" using an isolated copy of mo-lsp outside REPO_ROOT,
    #    with CONDA_PREFIX/MODULAR_HOME/mojo-on-PATH stripped and NO -I flags.
    with tempfile.TemporaryDirectory(prefix="mo_lsp_zero_") as td:
        td_path = Path(td)
        ws = td_path / "ws"
        cache_dir = td_path / "cache"
        iso_bin = _sota_copy_isolated_bin(td_path / "iso_bin")
        (ws / "src").mkdir(parents=True)
        (ws / "packages").mkdir()
        (ws / "third_party" / "extpkg").mkdir(parents=True)
        for ign, sym in (
            (".git", "IgnoredGitSentinel"),
            (".pixi", "IgnoredPixiSentinel"),
            (".magic", "IgnoredMagicSentinel"),
            (".cache", "IgnoredCacheSentinel"),
            ("build", "IgnoredBuildSentinel"),
            ("dist", "IgnoredDistSentinel"),
            ("node_modules", "IgnoredNmSentinel"),
            ("__pycache__", "IgnoredPySentinel"),
            ("target", "IgnoredTargetSentinel"),
        ):
            d = ws / ign
            d.mkdir(parents=True)
            (d / "ignored.mojo").write_text(f"struct {sym}:\n    var v: Int\n", encoding="utf-8")

        pkg_txt = "def pkg_greet() -> Int:\n    return 41\n"
        ext_init_txt = "from .helper import ext_value\n"
        ext_helper_txt = "def ext_value() -> Int:\n    return 1\n"
        app_txt = (
            "from pkg_helper import pkg_greet\n"
            "import extpkg\n"
            "def run_zero() -> Int:\n"
            "    var n: Int = pkg_greet() + extpkg.ext_value()\n"
            "    return n\n"
        )
        (ws / "packages" / "pkg_helper.mojo").write_text(pkg_txt, encoding="utf-8")
        (ws / "third_party" / "extpkg" / "__init__.mojo").write_text(ext_init_txt, encoding="utf-8")
        (ws / "third_party" / "extpkg" / "helper.mojo").write_text(ext_helper_txt, encoding="utf-8")
        app_p = ws / "src" / "app.mojo"
        app_p.write_text(app_txt, encoding="utf-8")
        has_std = _sota_link_std_mojoc(ws)

        env = _sota_scrub_mojo_env()

        # Variant A: workspaceFolders (cold isolated --cache-dir)
        client = _SotaLspClient(
            "mo-lsp",
            [str(iso_bin), "--cache-dir", str(cache_dir)],
            env,
            Path("/"),
        )
        try:
            init = client.initialize_custom(
                _sota_modern_init_params(
                    workspace_folders=[{"uri": ws.as_uri(), "name": "zero_ws"}]
                ),
                timeout=60.0,
            )
            _assert("error" not in init and "_error" not in init, f"zero-flag init failed: {init}")
            _sota_open_doc(client, app_p.as_uri(), app_txt)
            _sota_sync(client)

            pg_pos = _find_pos(app_txt, "pkg_greet()")
            h_pg = client.request("textDocument/hover", {"textDocument": {"uri": app_p.as_uri()}, "position": pg_pos})
            _assert("pkg_greet" in _hover_text(h_pg), f"cross-root hover pkg_greet failed: {h_pg}")
            d_pg = client.request("textDocument/definition", {"textDocument": {"uri": app_p.as_uri()}, "position": pg_pos})
            _assert(
                any(u.endswith("packages/pkg_helper.mojo") for u, _ in _def_targets(d_pg)),
                f"cross-root def pkg_greet failed: {_def_targets(d_pg)}",
            )

            ev_call = _find_pos(app_txt, "extpkg.ext_value()")
            ev_pos = {"line": ev_call["line"], "character": ev_call["character"] + 7}
            h_ev = client.request("textDocument/hover", {"textDocument": {"uri": app_p.as_uri()}, "position": ev_pos})
            _assert("ext_value" in _hover_text(h_ev), f"cross-root hover ext_value failed: {h_ev}")
            d_ev = client.request("textDocument/definition", {"textDocument": {"uri": app_p.as_uri()}, "position": ev_pos})
            _assert(
                any("third_party/extpkg" in u for u, _ in _def_targets(d_ev)),
                f"cross-root def ext_value failed: {_def_targets(d_ev)}",
            )

            comp_ext = client.request(
                "textDocument/completion",
                {"textDocument": {"uri": app_p.as_uri()}, "position": ev_pos},
            )
            _assert(
                "ext_value" in _completion_labels(comp_ext),
                f"cross-root completion extpkg. missing ext_value: {sorted(_completion_labels(comp_ext))[:20]}",
            )

            if has_std:
                int_pos = _find_pos(app_txt, "Int =")
                h_int = client.request("textDocument/hover", {"textDocument": {"uri": app_p.as_uri()}, "position": int_pos})
                _assert("Int" in _hover_text(h_int), f"zero-flag stdlib Int hover failed: {h_int}")
                pr_int = client.request("textDocument/prepareRename", {"textDocument": {"uri": app_p.as_uri()}, "position": int_pos})
                _assert(pr_int.get("result", "bad") is None, f"stdlib Int must not be renameable: {pr_int}")

            # Positive workspace/symbol control (closed file) + negative ignored-dir sentinel check
            ws_pos = client.request("workspace/symbol", {"query": "pkg_greet"}, timeout=15.0)
            _assert("error" not in ws_pos and "_error" not in ws_pos, f"workspace/symbol positive error: {ws_pos}")
            _assert("pkg_greet" in _symbol_names(ws_pos), f"workspace/symbol positive control missing pkg_greet: {_symbol_names(ws_pos)}")

            ws_ign = client.request("workspace/symbol", {"query": "Ignored"}, timeout=15.0)
            _assert("error" not in ws_ign and "_error" not in ws_ign, f"workspace/symbol ignored error: {ws_ign}")
            ign_names = _symbol_names(ws_ign)
            _assert(
                not any("Sentinel" in n for n in ign_names),
                f"ignored directories leaked into workspace/symbol: {ign_names}",
            )
            if has_std:
                # Variant A builds a cold .moimg after initialize advertises window.workDoneProgress: True.
                client.drain_events(0.2)
                cold_created_tokens = [
                    (r.get("params") or {}).get("token")
                    for r in client.server_requests
                    if r.get("method") == "window/workDoneProgress/create"
                ]
                _sota_assert_valid_progress(
                    client.progress_events,
                    require_non_empty=True,
                    created_tokens=cold_created_tokens,
                )
        finally:
            rc = client.shutdown()
            _assert(rc == 0, f"zero-flag variant A exit rc={rc}")

        if has_std:
            # Verify --doctor observes the warm .moimg cache hit produced by Variant A with real mmap timing.
            doc_hit_proc = subprocess.run(
                [str(iso_bin), "--cache-dir", str(cache_dir), "--doctor", str(ws), "--json"],
                cwd="/",
                env=env,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=30,
            )
            _assert(
                doc_hit_proc.returncode == 0,
                f"--doctor cache hit check failed rc={doc_hit_proc.returncode}: {doc_hit_proc.stderr!r}",
            )
            dh_data = json.loads(doc_hit_proc.stdout)
            _assert(
                dh_data.get("moimgCacheState") == "hit"
                and isinstance(dh_data.get("moimgMmapUs"), int)
                and not isinstance(dh_data.get("moimgMmapUs"), bool)
                and dh_data["moimgMmapUs"] >= 0,
                f"--doctor --json expected warm cache 'hit' after Variant A cold build: {dh_data!r}",
            )

        # Variant B: rootUri only (shares warm cache_dir from Variant A)
        client_b = _SotaLspClient(
            "mo-lsp",
            [str(iso_bin), "--cache-dir", str(cache_dir)],
            env,
            Path("/"),
        )
        try:
            init_b = client_b.initialize_custom(
                _sota_modern_init_params(root_uri=ws.as_uri()),
                timeout=60.0,
            )
            _assert("error" not in init_b and "_error" not in init_b, f"rootUri zero-flag init failed: {init_b}")
            _sota_open_doc(client_b, app_p.as_uri(), app_txt)
            _sota_sync(client_b)
            pg_pos = _find_pos(app_txt, "pkg_greet()")
            d_pg = client_b.request("textDocument/definition", {"textDocument": {"uri": app_p.as_uri()}, "position": pg_pos})
            _assert(
                any(u.endswith("packages/pkg_helper.mojo") for u, _ in _def_targets(d_pg)),
                f"rootUri variant def pkg_greet failed: {_def_targets(d_pg)}",
            )
        finally:
            rc = client_b.shutdown()
            _assert(rc == 0, f"zero-flag variant B exit rc={rc}")

    # 2. Project config files (mo-lsp.json, .mo-lsp.json, pixi.toml, mojoproject.toml, pyproject.toml)
    #    + Precedence: CLI > didChangeConfiguration > initializationOptions > project config file > defaults
    with tempfile.TemporaryDirectory(prefix="mo_lsp_cfg_") as td:
        ws = Path(td)
        (ws / "custom_inc").mkdir()
        (ws / "excluded_dir").mkdir()
        (ws / "custom_inc" / "custom_mod.mojo").write_text("def custom_val() -> Int:\n    return 5\n", encoding="utf-8")
        (ws / "excluded_dir" / "excl_mod.mojo").write_text("struct ExcludedCfgWidget:\n    var x: Int\n", encoding="utf-8")
        app_txt = (
            "from custom_mod import custom_val\n"
            "def cfg_entry(x: Int) -> Int:\n"
            "    var y = x + custom_val()\n"
            "    return y\n"
        )
        app_p = ws / "app.mojo"
        app_p.write_text(app_txt, encoding="utf-8")
        (ws / "mo-lsp.json").write_text(
            json.dumps(
                {
                    "includePaths": ["custom_inc"],
                    "excludePaths": ["excluded_dir"],
                    "codeLens": {"enabled": False},
                    "inlayHints": {"enabled": False},
                    "completion": {"autoImport": False, "postfix": False},
                    "diagnostics": {"unusedWarnings": True},
                    "formatting": {"enabled": True, "onType": True, "tabSize": 4, "insertSpaces": True},
                }
            ),
            encoding="utf-8",
        )
        client = _SotaLspClient("mo-lsp", [str(DEFAULT_V4_BIN), "--disable-prebuilt-packages"], os.environ.copy(), Path("/"))
        try:
            client.initialize_custom(_sota_modern_init_params(workspace_folders=[{"uri": ws.as_uri(), "name": "cfg"}]))
            _sota_open_doc(client, app_p.as_uri(), app_txt)
            _sota_sync(client)
            d_cv = client.request("textDocument/definition", {"textDocument": {"uri": app_p.as_uri()}, "position": _find_pos(app_txt, "custom_val()")})
            _assert(any(u.endswith("custom_inc/custom_mod.mojo") for u, _ in _def_targets(d_cv)), f"mo-lsp.json includePaths failed: {_def_targets(d_cv)}")
            ws_pos_cfg = client.request("workspace/symbol", {"query": "cfg_entry"})
            _assert("error" not in ws_pos_cfg and "cfg_entry" in _symbol_names(ws_pos_cfg), f"cfg positive control missing cfg_entry: {ws_pos_cfg}")
            ws_excl = client.request("workspace/symbol", {"query": "ExcludedCfgWidget"})
            _assert("error" not in ws_excl and "_error" not in ws_excl, f"excludePaths workspace/symbol error: {ws_excl}")
            _assert("ExcludedCfgWidget" not in _symbol_names(ws_excl), f"excludePaths ignored: {_symbol_names(ws_excl)}")
            cl = client.request("textDocument/codeLens", {"textDocument": {"uri": app_p.as_uri()}})
            _assert(cl.get("result") == [], f"mo-lsp.json codeLens.enabled=false failed: {cl}")
            ih = client.request(
                "textDocument/inlayHint",
                {"textDocument": {"uri": app_p.as_uri()}, "range": {"start": {"line": 0, "character": 0}, "end": {"line": 4, "character": 0}}},
            )
            _assert(ih.get("result") == [], f"mo-lsp.json inlayHints.enabled=false failed: {ih}")
        finally:
            _assert(client.shutdown() == 0, "mo-lsp.json session exit != 0")

        # Precedence: initializationOptions overrides mo-lsp.json (codeLens -> true),
        # mo-lsp.json keeps inlayHints=false, then didChangeConfiguration overrides both!
        client_p = _SotaLspClient("mo-lsp", [str(DEFAULT_V4_BIN), "--disable-prebuilt-packages"], os.environ.copy(), Path("/"))
        try:
            client_p.initialize_custom(
                _sota_modern_init_params(
                    workspace_folders=[{"uri": ws.as_uri(), "name": "prec"}],
                    init_options={"codeLens": {"enabled": True}},
                )
            )
            _sota_open_doc(client_p, app_p.as_uri(), app_txt)
            _sota_sync(client_p)
            cl_io = client_p.request("textDocument/codeLens", {"textDocument": {"uri": app_p.as_uri()}})
            _assert(isinstance(cl_io.get("result"), list) and len(cl_io["result"]) >= 1, f"initOptions must override config file codeLens: {cl_io}")
            ih_cfg = client_p.request(
                "textDocument/inlayHint",
                {"textDocument": {"uri": app_p.as_uri()}, "range": {"start": {"line": 0, "character": 0}, "end": {"line": 4, "character": 0}}},
            )
            _assert(ih_cfg.get("result") == [], f"config file inlayHints=false must still apply: {ih_cfg}")
            client_p.notify(
                "workspace/didChangeConfiguration",
                {"settings": {"codeLens": {"enabled": False}, "inlayHints": {"enabled": True}}},
            )
            _sota_sync(client_p)
            cl_dc = client_p.request("textDocument/codeLens", {"textDocument": {"uri": app_p.as_uri()}})
            _assert(cl_dc.get("result") == [], f"didChangeConfiguration must override initOptions codeLens: {cl_dc}")
            ih_dc = client_p.request(
                "textDocument/inlayHint",
                {"textDocument": {"uri": app_p.as_uri()}, "range": {"start": {"line": 0, "character": 0}, "end": {"line": 4, "character": 0}}},
            )
            _assert(isinstance(ih_dc.get("result"), list) and len(ih_dc["result"]) >= 1, f"didChangeConfiguration must override config file inlayHints: {ih_dc}")
        finally:
            _assert(client_p.shutdown() == 0, "precedence session exit != 0")

    # Config toggle effectiveness: completion.{autoImport,postfix} and formatting.{enabled,onType}
    with tempfile.TemporaryDirectory(prefix="mo_lsp_toggles_") as td:
        ws = Path(td)
        (ws / "auto_src.mojo").write_text("def ToggledAutoSym() -> Int:\n    return 7\n", encoding="utf-8")
        tog_txt = (
            "def local_tog(val: Int) -> Int:\n"
            "    var keep_local = val\n"
            "    _ = Tog\n"
            "    val.print\n"
            "    return keep_local\n"
        )
        unfmt_tog = "def ugly( x:Int )->Int:\n  return  x"
        tog_p = ws / "tog.mojo"
        unfmt_p = ws / "unfmt.mojo"
        tog_p.write_text(tog_txt, encoding="utf-8")
        unfmt_p.write_text(unfmt_tog, encoding="utf-8")
        (ws / "mo-lsp.json").write_text(
            json.dumps(
                {
                    "completion": {"autoImport": False, "postfix": False},
                    "formatting": {"enabled": False, "onType": False},
                }
            ),
            encoding="utf-8",
        )
        cl_tog = _SotaLspClient("mo-lsp", [str(DEFAULT_V4_BIN), "--disable-prebuilt-packages"], os.environ.copy(), ws)
        try:
            cl_tog.initialize_custom(_sota_modern_init_params(workspace_folders=[{"uri": ws.as_uri(), "name": "tog"}]))
            _sota_open_doc(cl_tog, tog_p.as_uri(), tog_txt)
            _sota_open_doc(cl_tog, unfmt_p.as_uri(), unfmt_tog)
            _sota_sync(cl_tog)

            ai_off_resp = cl_tog.request(
                "textDocument/completion",
                {"textDocument": {"uri": tog_p.as_uri()}, "position": _sota_pos_after_u16(tog_txt, "_ = Tog")},
            )
            _assert("error" not in ai_off_resp and "_error" not in ai_off_resp, f"autoImport=false completion error: {ai_off_resp}")
            ai_off_items = _sota_completion_items(ai_off_resp)
            _assert(
                all(it.get("label") != "ToggledAutoSym" for it in ai_off_items),
                f"completion.autoImport=false leaked ToggledAutoSym: {[i.get('label') for i in ai_off_items[:15]]}",
            )
            pos_comp = cl_tog.request(
                "textDocument/completion",
                {"textDocument": {"uri": tog_p.as_uri()}, "position": _sota_pos_after_u16(tog_txt, "return ")},
            )
            _assert("keep_local" in _completion_labels(pos_comp), f"completion positive control missing keep_local: {_completion_labels(pos_comp)}")

            pf_off_resp = cl_tog.request(
                "textDocument/completion",
                {"textDocument": {"uri": tog_p.as_uri()}, "position": _sota_pos_after_u16(tog_txt, "val.print")},
            )
            _assert("error" not in pf_off_resp and "_error" not in pf_off_resp, f"postfix=false completion error: {pf_off_resp}")
            pf_off_items = _sota_completion_items(pf_off_resp)
            _assert(
                not any(
                    "print" in str(it.get("label") or "")
                    and isinstance(it.get("additionalTextEdits"), list)
                    and len(it["additionalTextEdits"]) >= 1
                    for it in pf_off_items
                ),
                f"completion.postfix=false emitted postfix .print edit: {pf_off_items[:10]}",
            )

            fmt_off = cl_tog.request(
                "textDocument/formatting",
                {"textDocument": {"uri": unfmt_p.as_uri()}, "options": {"tabSize": 4, "insertSpaces": True}},
            )
            _assert(fmt_off.get("result") == [], f"formatting.enabled=false must return []: {fmt_off}")

            ot_p = ws / "ot_off.mojo"
            _sota_open_doc(cl_tog, ot_p.as_uri(), "def f():\n\n")
            ot_off = cl_tog.request(
                "textDocument/onTypeFormatting",
                {"textDocument": {"uri": ot_p.as_uri()}, "position": {"line": 1, "character": 0}, "ch": "\n", "options": {"tabSize": 4, "insertSpaces": True}},
            )
            _assert(ot_off.get("result") == [], f"formatting.onType=false must return []: {ot_off}")
        finally:
            _assert(cl_tog.shutdown() == 0, "config toggles session exit != 0")

    # Dotfile .mo-lsp.json and [tool.mo-lsp] in pixi.toml, mojoproject.toml, pyproject.toml
    toml_cases = [
        (".mo-lsp.json", json.dumps({"includePaths": ["extra_m"], "codeLens": {"enabled": False}})),
        ("pixi.toml", '[project]\nname = "demo"\n\n[tool.mo-lsp]\nincludePaths = ["extra_m"]\n\n[tool.mo-lsp.codeLens]\nenabled = false\n'),
        ("mojoproject.toml", '[project]\nname = "demo"\n\n[tool.mo-lsp]\nincludePaths = ["extra_m"]\n\n[tool.mo-lsp.codeLens]\nenabled = false\n'),
        ("pyproject.toml", '[project]\nname = "demo"\n\n[tool.mo-lsp]\nincludePaths = ["extra_m"]\n\n[tool.mo-lsp.codeLens]\nenabled = false\n'),
    ]
    for cfg_name, cfg_body in toml_cases:
        with tempfile.TemporaryDirectory(prefix="mo_lsp_toml_") as td:
            ws = Path(td)
            (ws / "extra_m").mkdir()
            (ws / "extra_m" / "mmod.mojo").write_text("def from_cfg_mod() -> Int:\n    return 9\n", encoding="utf-8")
            (ws / cfg_name).write_text(cfg_body, encoding="utf-8")
            main_txt = "from mmod import from_cfg_mod\ndef run_m() -> Int:\n    return from_cfg_mod()\n"
            main_p = ws / "main.mojo"
            main_p.write_text(main_txt, encoding="utf-8")
            client_t = _SotaLspClient("mo-lsp", [str(DEFAULT_V4_BIN), "--disable-prebuilt-packages"], os.environ.copy(), Path("/"))
            try:
                client_t.initialize_custom(_sota_modern_init_params(workspace_folders=[{"uri": ws.as_uri(), "name": cfg_name}]))
                _sota_open_doc(client_t, main_p.as_uri(), main_txt)
                _sota_sync(client_t)
                d_m = client_t.request("textDocument/definition", {"textDocument": {"uri": main_p.as_uri()}, "position": _find_pos(main_txt, "from_cfg_mod()")})
                _assert(
                    any(u.endswith("extra_m/mmod.mojo") for u, _ in _def_targets(d_m)),
                    f"{cfg_name}: includePaths failed -> {_def_targets(d_m)}",
                )
                cl_t = client_t.request("textDocument/codeLens", {"textDocument": {"uri": main_p.as_uri()}})
                _assert(cl_t.get("result") == [], f"{cfg_name}: codeLens.enabled=false failed -> {cl_t}")
            finally:
                _assert(client_t.shutdown() == 0, f"{cfg_name}: exit != 0")

    # 3. CLI flag precedence (--max-workspace-files 2 overrides config file & didChangeConfiguration)
    with tempfile.TemporaryDirectory(prefix="mo_lsp_cliprec_") as td:
        ws = Path(td)
        (ws / "mo-lsp.json").write_text(json.dumps({"maxWorkspaceFiles": 50}), encoding="utf-8")
        for i in range(15):
            (ws / f"cap_{i:02d}.mojo").write_text(f"struct CliCapWidget{i:02d}:\n    var v: Int\n", encoding="utf-8")
        client_cli = _SotaLspClient(
            "mo-lsp",
            [str(DEFAULT_V4_BIN), "--disable-prebuilt-packages", "--max-workspace-files", "2"],
            os.environ.copy(),
            ws,
        )
        try:
            client_cli.initialize_custom(_sota_modern_init_params(workspace_folders=[{"uri": ws.as_uri(), "name": "cliprec"}]))
            client_cli.notify("workspace/didChangeConfiguration", {"settings": {"maxWorkspaceFiles": 50}})
            _sota_sync(client_cli)
            ws_cap = client_cli.request("workspace/symbol", {"query": "CliCapWidget"}, timeout=15.0)
            _assert("error" not in ws_cap and "_error" not in ws_cap, f"CLI precedence workspace/symbol error: {ws_cap}")
            found_cap = {n for n in _symbol_names(ws_cap) if n.startswith("CliCapWidget")}
            _assert(
                1 <= len(found_cap) <= 2,
                f"CLI --max-workspace-files 2 must override config/didChangeConfiguration (got {len(found_cap)}: {sorted(found_cap)})",
            )
        finally:
            _assert(client_cli.shutdown() == 0, "CLI precedence session exit != 0")

    # 4. Walker hygiene: src/ and tools/ (after third_party/ and vendor/) discovered despite 80 vendored files and --max-workspace-files 10
    with tempfile.TemporaryDirectory(prefix="mo_lsp_walk_") as td:
        ws = Path(td)
        (ws / "src").mkdir()
        (ws / "tools").mkdir()
        (ws / "third_party" / "biglib").mkdir(parents=True)
        (ws / "vendor" / "bigvendor").mkdir(parents=True)
        (ws / "src" / "alpha.mojo").write_text("struct SrcPriorityWidget:\n    var v: Int\n", encoding="utf-8")
        (ws / "tools" / "zeta.mojo").write_text("struct ZetaToolsWidget:\n    var v: Int\n", encoding="utf-8")
        for i in range(40):
            (ws / "third_party" / "biglib" / f"mod_{i:03d}.mojo").write_text(f"struct ThirdPartyMod{i:03d}:\n    var v: Int\n", encoding="utf-8")
            (ws / "vendor" / "bigvendor" / f"vmod_{i:03d}.mojo").write_text(f"struct VendorMod{i:03d}:\n    var v: Int\n", encoding="utf-8")
        client_w = _SotaLspClient(
            "mo-lsp",
            [str(DEFAULT_V4_BIN), "--disable-prebuilt-packages", "--max-workspace-files", "10", "-I", str(ws)],
            os.environ.copy(),
            ws,
        )
        try:
            client_w.initialize_custom(_sota_modern_init_params(workspace_folders=[{"uri": ws.as_uri(), "name": "walk"}]))
            ws_src = client_w.request("workspace/symbol", {"query": "SrcPriorityWidget"}, timeout=15.0)
            _assert("error" not in ws_src and "SrcPriorityWidget" in _symbol_names(ws_src), f"src/ starved by third_party/vendor/: {_symbol_names(ws_src)}")
            ws_tools = client_w.request("workspace/symbol", {"query": "ZetaToolsWidget"}, timeout=15.0)
            _assert("error" not in ws_tools and "ZetaToolsWidget" in _symbol_names(ws_tools), f"tools/ starved by third_party/vendor/: {_symbol_names(ws_tools)}")
        finally:
            _assert(client_w.shutdown() == 0, "walker hygiene session exit != 0")

    print("[PASS] test_sota_zero_flag_discovery_and_config")


def test_sota_lifecycle_ws_b() -> None:
    # 1. Dynamic watchers + workDoneProgress + live didChangeConfiguration + refresh requests
    with tempfile.TemporaryDirectory(prefix="mo_lsp_wsb_") as td:
        td_path = Path(td)
        ws = td_path / "ws"
        cache_dir = td_path / "cold_cache"
        ws.mkdir()
        _sota_link_std_mojoc(ws)
        sample_txt = (
            "def live_fn(x: Int) -> Int:\n"
            "    var doubled = x * 2\n"
            "    return doubled\n"
        )
        sample_p = ws / "live.mojo"
        sample_p.write_text(sample_txt, encoding="utf-8")

        client = _SotaLspClient(
            "mo-lsp",
            [str(DEFAULT_V4_BIN), "--cache-dir", str(cache_dir), "-I", str(ws)],
            os.environ.copy(),
            ws,
        )
        try:
            init = client.initialize_custom(
                _sota_modern_init_params(workspace_folders=[{"uri": ws.as_uri(), "name": "wsb"}]),
                timeout=60.0,
            )
            _assert("error" not in init and "_error" not in init, f"wsb init failed: {init}")

            reg_req = client.wait_for_server_request("client/registerCapability", timeout=3.0)
            _assert(reg_req is not None, f"missing client/registerCapability; saw {client.server_requests}")
            client.drain_events(0.2)
            globs = _sota_collect_watch_globs(client.server_requests)
            _assert(
                _SOTA_REQUIRED_WATCH_GLOBS.issubset(globs),
                f"missing required watcher globs:\n  got={sorted(globs)}\n  required={sorted(_SOTA_REQUIRED_WATCH_GLOBS)}",
            )

            _sota_open_doc(client, sample_p.as_uri(), sample_txt)
            _ = client.request("textDocument/diagnostic", {"textDocument": {"uri": sample_p.as_uri()}}, timeout=20.0)
            _ = client.request("workspace/symbol", {"query": "live_fn"}, timeout=15.0)
            _sota_sync(client)
            client.drain_events(0.2)
            # Note: cold .moimg builds launched via LspServerV4.__init__ happen before `initialize`
            # advertises window.workDoneProgress; require non-empty $/progress whenever any token
            # was created via window/workDoneProgress/create, and always validate lifecycle strictly.
            created_tokens = [
                (r.get("params") or {}).get("token")
                for r in client.server_requests
                if r.get("method") == "window/workDoneProgress/create"
            ]
            _sota_assert_valid_progress(
                client.progress_events,
                require_non_empty=bool(created_tokens),
                created_tokens=created_tokens,
            )

            # Verify live didChangeConfiguration toggles + workspace/*/refresh requests
            cl_on = client.request("textDocument/codeLens", {"textDocument": {"uri": sample_p.as_uri()}})
            _assert(isinstance(cl_on.get("result"), list) and len(cl_on["result"]) >= 1, f"expected initial codeLens: {cl_on}")
            ih_on = client.request(
                "textDocument/inlayHint",
                {"textDocument": {"uri": sample_p.as_uri()}, "range": {"start": {"line": 0, "character": 0}, "end": {"line": 3, "character": 0}}},
            )
            _assert(isinstance(ih_on.get("result"), list) and len(ih_on["result"]) >= 1, f"expected initial inlayHints: {ih_on}")

            prev_len = len(client.server_requests)
            client.notify(
                "workspace/didChangeConfiguration",
                {"settings": {"codeLens": {"enabled": False}, "inlayHints": {"enabled": False}}},
            )
            fresh_ih = client.wait_for_server_request("workspace/inlayHint/refresh", timeout=2.0, after_index=prev_len)
            _assert(fresh_ih is not None, f"missing fresh workspace/inlayHint/refresh after didChangeConfiguration; saw {client.server_requests[prev_len:]}")
            _sota_sync(client)
            client.drain_events(0.3)
            refresh_methods = {str(r.get("method") or "") for r in client.server_requests[prev_len:]}
            for expected_refresh in (
                "workspace/inlayHint/refresh",
                "workspace/codeLens/refresh",
                "workspace/diagnostic/refresh",
            ):
                _assert(
                    expected_refresh in refresh_methods,
                    f"missing {expected_refresh} after didChangeConfiguration; got {sorted(refresh_methods)}",
                )
            # If semanticTokens/refresh was emitted, ensure it carried a valid server request id.
            for r in client.server_requests[prev_len:]:
                if r.get("method") == "workspace/semanticTokens/refresh":
                    _assert(r.get("id") is not None, f"semanticTokens/refresh missing id: {r}")

            cl_off = client.request("textDocument/codeLens", {"textDocument": {"uri": sample_p.as_uri()}})
            _assert(cl_off.get("result") == [], f"expected codeLens=[] when disabled: {cl_off}")
            ih_off = client.request(
                "textDocument/inlayHint",
                {"textDocument": {"uri": sample_p.as_uri()}, "range": {"start": {"line": 0, "character": 0}, "end": {"line": 3, "character": 0}}},
            )
            _assert(ih_off.get("result") == [], f"expected inlayHint=[] when disabled: {ih_off}")

            client.notify(
                "workspace/didChangeConfiguration",
                {"settings": {"codeLens": {"enabled": True}, "inlayHints": {"enabled": True}}},
            )
            _sota_sync(client)
            cl_re = client.request("textDocument/codeLens", {"textDocument": {"uri": sample_p.as_uri()}})
            _assert(isinstance(cl_re.get("result"), list) and len(cl_re["result"]) >= 1, f"expected codeLens restored: {cl_re}")
        finally:
            _assert(client.shutdown() == 0, "wsb primary session exit != 0")

        # Negative capability gating: workDoneProgress=False, dynamicRegistration=False, refreshSupport=False
        neg_caps = _sota_modern_client_caps()
        neg_caps["window"]["workDoneProgress"] = False
        neg_caps["workspace"]["didChangeWatchedFiles"]["dynamicRegistration"] = False
        neg_caps["workspace"]["inlayHint"]["refreshSupport"] = False
        neg_caps["workspace"]["codeLens"]["refreshSupport"] = False
        neg_caps["workspace"]["semanticTokens"]["refreshSupport"] = False
        neg_caps["workspace"]["diagnostics"]["refreshSupport"] = False
        cl_neg = _SotaLspClient(
            "mo-lsp",
            [str(DEFAULT_V4_BIN), "--cache-dir", str(cache_dir), "-I", str(ws)],
            os.environ.copy(),
            ws,
        )
        try:
            init_neg = cl_neg.initialize_custom(
                _sota_modern_init_params(workspace_folders=[{"uri": ws.as_uri(), "name": "neg"}], caps=neg_caps),
                timeout=60.0,
            )
            _assert("error" not in init_neg and "_error" not in init_neg, f"neg cap init failed: {init_neg}")
            _sota_open_doc(cl_neg, sample_p.as_uri(), sample_txt)
            _ = cl_neg.request("textDocument/diagnostic", {"textDocument": {"uri": sample_p.as_uri()}}, timeout=20.0)
            _ = cl_neg.request("workspace/symbol", {"query": "live_fn"}, timeout=15.0)
            cl_neg.notify("workspace/didChangeConfiguration", {"settings": {"codeLens": {"enabled": False}}})
            _sota_sync(cl_neg)
            cl_neg.drain_events(0.3)
            neg_methods = {str(r.get("method") or "") for r in cl_neg.server_requests}
            for forbidden in (
                "window/workDoneProgress/create",
                "client/registerCapability",
                "workspace/inlayHint/refresh",
                "workspace/codeLens/refresh",
                "workspace/semanticTokens/refresh",
                "workspace/diagnostic/refresh",
            ):
                _assert(
                    forbidden not in neg_methods,
                    f"server sent {forbidden} despite client advertising False: {sorted(neg_methods)}",
                )
            _assert(not cl_neg.progress_events, f"server sent $/progress despite workDoneProgress=False: {cl_neg.progress_events}")
        finally:
            _assert(cl_neg.shutdown() == 0, "neg cap session exit != 0")

    # 2. Watched config reload (create=1, update=2, delete=3 in clean session)
    with tempfile.TemporaryDirectory(prefix="mo_lsp_watchcfg_") as td:
        ws = Path(td)
        (ws / "extra_dir").mkdir()
        (ws / "extra_dir" / "extra_mod.mojo").write_text("struct ReloadedExtraWidget:\n    var v: Int\n", encoding="utf-8")
        main_txt = "def watch_fn() -> Int:\n    return 1\n"
        main_p = ws / "main.mojo"
        main_p.write_text(main_txt, encoding="utf-8")
        cfg_p = ws / "mo-lsp.json"
        client_c = _SotaLspClient("mo-lsp", [str(DEFAULT_V4_BIN), "--disable-prebuilt-packages"], os.environ.copy(), Path("/"))
        try:
            client_c.initialize_custom(_sota_modern_init_params(workspace_folders=[{"uri": ws.as_uri(), "name": "wcfg"}]))
            _sota_open_doc(client_c, main_p.as_uri(), main_txt)
            _sota_sync(client_c)
            cl_init = client_c.request("textDocument/codeLens", {"textDocument": {"uri": main_p.as_uri()}})
            _assert(isinstance(cl_init.get("result"), list) and len(cl_init["result"]) >= 1, f"expected default codeLens: {cl_init}")

            cfg_p.write_text(json.dumps({"codeLens": {"enabled": False}}), encoding="utf-8")
            client_c.notify("workspace/didChangeWatchedFiles", {"changes": [{"uri": cfg_p.as_uri(), "type": 1}]})
            _sota_sync(client_c)
            cl_dis = client_c.request("textDocument/codeLens", {"textDocument": {"uri": main_p.as_uri()}})
            _assert(cl_dis.get("result") == [], f"watched mo-lsp.json create failed to disable codeLens: {cl_dis}")

            cfg_p.write_text(json.dumps({"codeLens": {"enabled": True}, "includePaths": ["extra_dir"]}), encoding="utf-8")
            client_c.notify("workspace/didChangeWatchedFiles", {"changes": [{"uri": cfg_p.as_uri(), "type": 2}]})
            _sota_sync(client_c)
            cl_en = client_c.request("textDocument/codeLens", {"textDocument": {"uri": main_p.as_uri()}})
            _assert(isinstance(cl_en.get("result"), list) and len(cl_en["result"]) >= 1, f"watched mo-lsp.json update failed to enable codeLens: {cl_en}")
            ws_re = client_c.request("workspace/symbol", {"query": "ReloadedExtraWidget"})
            _assert("error" not in ws_re and "ReloadedExtraWidget" in _symbol_names(ws_re), f"watched mo-lsp.json includePaths reload failed: {_symbol_names(ws_re)}")

            # Delete config (type=3) after disabling codeLens -> must revert to defaults (enabled=True)
            cfg_p.write_text(json.dumps({"codeLens": {"enabled": False}}), encoding="utf-8")
            client_c.notify("workspace/didChangeWatchedFiles", {"changes": [{"uri": cfg_p.as_uri(), "type": 2}]})
            _sota_sync(client_c)
            _assert(client_c.request("textDocument/codeLens", {"textDocument": {"uri": main_p.as_uri()}}).get("result") == [], "pre-delete disable failed")
            cfg_p.unlink()
            client_c.notify("workspace/didChangeWatchedFiles", {"changes": [{"uri": cfg_p.as_uri(), "type": 3}]})
            _sota_sync(client_c)
            cl_del = client_c.request("textDocument/codeLens", {"textDocument": {"uri": main_p.as_uri()}})
            _assert(isinstance(cl_del.get("result"), list) and len(cl_del["result"]) >= 1, f"watched mo-lsp.json delete (type=3) failed to restore default codeLens: {cl_del}")
        finally:
            _assert(client_c.shutdown() == 0, "watched config reload exit != 0")

    # 3. Live workspace/didChangeWorkspaceFolders (added / removed, with positive FolderAWidget control)
    with tempfile.TemporaryDirectory(prefix="mo_lsp_wsf_") as td:
        fa = Path(td) / "folder_a"
        fb = Path(td) / "folder_b"
        fa.mkdir()
        fb.mkdir()
        (fa / "a_mod.mojo").write_text("struct FolderAWidget:\n    var v: Int\n", encoding="utf-8")
        (fb / "b_mod.mojo").write_text("struct FolderBWidget:\n    var v: Int\n", encoding="utf-8")
        client_f = _SotaLspClient("mo-lsp", [str(DEFAULT_V4_BIN), "--disable-prebuilt-packages"], os.environ.copy(), Path("/"))
        try:
            client_f.initialize_custom(_sota_modern_init_params(workspace_folders=[{"uri": fa.as_uri(), "name": "a"}]))
            ws_a0 = client_f.request("workspace/symbol", {"query": "FolderAWidget"})
            _assert("error" not in ws_a0 and "FolderAWidget" in _symbol_names(ws_a0), f"folder_a missing initially: {ws_a0}")
            ws_before = client_f.request("workspace/symbol", {"query": "FolderBWidget"})
            _assert("error" not in ws_before and "_error" not in ws_before, f"folder_b before-add error: {ws_before}")
            _assert("FolderBWidget" not in _symbol_names(ws_before), f"folder_b leaked before add: {_symbol_names(ws_before)}")

            client_f.notify(
                "workspace/didChangeWorkspaceFolders",
                {"event": {"added": [{"uri": fb.as_uri(), "name": "b"}], "removed": []}},
            )
            _sota_sync(client_f)
            ws_a1 = client_f.request("workspace/symbol", {"query": "FolderAWidget"})
            _assert("error" not in ws_a1 and "FolderAWidget" in _symbol_names(ws_a1), f"folder_a lost after add: {ws_a1}")
            ws_added = client_f.request("workspace/symbol", {"query": "FolderBWidget"})
            _assert("error" not in ws_added and "FolderBWidget" in _symbol_names(ws_added), f"folder_b missing after add: {_symbol_names(ws_added)}")

            client_f.notify(
                "workspace/didChangeWorkspaceFolders",
                {"event": {"added": [], "removed": [{"uri": fb.as_uri(), "name": "b"}]}},
            )
            _sota_sync(client_f)
            ws_a2 = client_f.request("workspace/symbol", {"query": "FolderAWidget"})
            _assert("error" not in ws_a2 and "FolderAWidget" in _symbol_names(ws_a2), f"folder_a lost after removing folder_b: {ws_a2}")
            ws_removed = client_f.request("workspace/symbol", {"query": "FolderBWidget"})
            _assert("error" not in ws_removed and "_error" not in ws_removed, f"folder_b remove error: {ws_removed}")
            _assert("FolderBWidget" not in _symbol_names(ws_removed), f"folder_b persisted after remove: {_symbol_names(ws_removed)}")
        finally:
            _assert(client_f.shutdown() == 0, "workspaceFolders exit != 0")

    # 4. Clean `exit` cancellation under active heavy request (stdout drained concurrently, rc == 1)
    heavy_target = REPO_ROOT / "src" / "mo_v4" / "sema_expr" / "check_body.mojo"
    heavy_text = heavy_target.read_text(encoding="utf-8")
    client_x = _SotaLspClient(
        "mo-lsp",
        [str(DEFAULT_V4_BIN), "--disable-prebuilt-packages", "-I", str(REPO_ROOT / "src"), "-I", str(REPO_ROOT / "third_party" / "perno")],
        os.environ.copy(),
        REPO_ROOT,
    )
    try:
        client_x.initialize_custom(_sota_modern_init_params(workspace_folders=[{"uri": REPO_ROOT.as_uri(), "name": "repo"}]))
        _sota_open_doc(client_x, heavy_target.as_uri(), heavy_text)
        _sota_sync(client_x)
        client_x.start_stdout_drain()
        client_x.send_request_async("textDocument/diagnostic", {"textDocument": {"uri": heavy_target.as_uri()}})
        client_x.send_request_async("workspace/symbol", {"query": "check"})
        time.sleep(0.02)
        t_exit0 = time.monotonic()
        client_x.send_raw_exit()
        rc = client_x.wait_exit(timeout=2.0)
        exit_elapsed = (
            client_x.last_exit_elapsed
            if client_x.last_exit_elapsed is not None
            else (time.monotonic() - t_exit0)
        )
        _assert(
            rc == 1,
            f"exit without shutdown under active request must return 1 (LSP 3.17), got rc={rc} in {exit_elapsed:.2f}s",
        )
        _assert(exit_elapsed <= 2.0, f"exit cancellation exceeded 2.0s: {exit_elapsed:.2f}s")
    finally:
        client_x.shutdown()

    # 5. Notebook didClose & 0-Mojo-cell hygiene (verify cell diag clearing + zero mo-notebook:// publishes)
    with tempfile.TemporaryDirectory(prefix="mo_lsp_nbhyg_") as td:
        nb_path = Path(td) / "hygiene.ipynb"
        nb_uri = nb_path.as_uri()
        c0_uri = f"vscode-notebook-cell:{nb_path.as_posix()}#c0"
        c1_uri = f"vscode-notebook-cell:{nb_path.as_posix()}#c1"
        err_cell = "def bad_nb() -> Int:\n    return unknown_nb_err\n"

        zero_nb_path = Path(td) / "zero_mojo.ipynb"
        zero_nb_uri = zero_nb_path.as_uri()
        z0_uri = f"vscode-notebook-cell:{zero_nb_path.as_posix()}#z0"
        z1_uri = f"vscode-notebook-cell:{zero_nb_path.as_posix()}#z1"

        client_n = _SotaLspClient("mo-lsp", [str(DEFAULT_V4_BIN), "--disable-prebuilt-packages"], os.environ.copy(), Path(td))
        try:
            client_n.initialize_custom(_sota_modern_init_params(workspace_folders=[{"uri": Path(td).as_uri(), "name": "nb"}]))
            client_n.diag_events.clear()

            # Notebook starting with 0 Mojo cells (markdown + python only)
            client_n.notify(
                "notebookDocument/didOpen",
                {
                    "notebookDocument": {
                        "uri": zero_nb_uri,
                        "notebookType": "jupyter-notebook",
                        "version": 1,
                        "cells": [{"kind": 1, "document": z0_uri}, {"kind": 2, "document": z1_uri}],
                    },
                    "cellTextDocuments": [
                        {"uri": z0_uri, "languageId": "markdown", "version": 1, "text": "# Intro\n"},
                        {"uri": z1_uri, "languageId": "python", "version": 1, "text": "x = 1\n"},
                    ],
                },
            )
            _sota_sync(client_n)
            client_n.drain_events(0.2)
            client_n.notify(
                "notebookDocument/didClose",
                {"notebookDocument": {"uri": zero_nb_uri}, "cellTextDocuments": [{"uri": z0_uri}, {"uri": z1_uri}]},
            )
            _sota_sync(client_n)
            client_n.drain_events(0.2)

            # Notebook with Mojo error cell -> remove Mojo cell -> re-add -> didClose
            client_n.notify(
                "notebookDocument/didOpen",
                {
                    "notebookDocument": {
                        "uri": nb_uri,
                        "notebookType": "jupyter-notebook",
                        "version": 1,
                        "cells": [{"kind": 2, "document": c0_uri}, {"kind": 2, "document": c1_uri}],
                    },
                    "cellTextDocuments": [
                        {"uri": c0_uri, "languageId": "mojo", "version": 1, "text": err_cell},
                        {"uri": c1_uri, "languageId": "python", "version": 1, "text": "x = 1\n"},
                    ],
                },
            )
            _sota_sync(client_n)
            _assert(len(_sota_push_diags_for_uri(client_n, c0_uri)) >= 1, "expected cell c0 error diagnostic")

            # Remove Mojo cell -> 0 Mojo cells remain; c0_uri diagnostics must be cleared to []
            after_rm = len(client_n.diag_events)
            client_n.notify(
                "notebookDocument/didChange",
                {
                    "notebookDocument": {"uri": nb_uri, "version": 2},
                    "change": {
                        "cells": {
                            "structure": {
                                "array": {"start": 0, "deleteCount": 1, "cells": []},
                                "didClose": [{"uri": c0_uri}],
                            }
                        }
                    },
                },
            )
            _sota_sync(client_n)
            client_n.drain_events(0.3)
            cleared_rm = _sota_push_diags_for_uri(client_n, c0_uri, timeout=1.0, after_index=after_rm)
            _assert(cleared_rm == [], f"expected c0_uri diagnostics cleared on cell removal, got: {cleared_rm}")

            # Re-add Mojo cell with error, verify diag reappears, then didClose notebook
            after_readd = len(client_n.diag_events)
            client_n.notify(
                "notebookDocument/didChange",
                {
                    "notebookDocument": {"uri": nb_uri, "version": 3},
                    "change": {
                        "cells": {
                            "structure": {
                                "array": {"start": 0, "deleteCount": 0, "cells": [{"kind": 2, "document": c0_uri}]},
                                "didOpen": [{"uri": c0_uri, "languageId": "mojo", "version": 3, "text": err_cell}],
                            }
                        }
                    },
                },
            )
            _sota_sync(client_n)
            client_n.drain_events(0.2)
            _assert(
                len(_sota_push_diags_for_uri(client_n, c0_uri, after_index=after_readd)) >= 1,
                "expected cell c0 error diagnostic after re-add",
            )

            after_close = len(client_n.diag_events)
            client_n.notify(
                "notebookDocument/didClose",
                {"notebookDocument": {"uri": nb_uri}, "cellTextDocuments": [{"uri": c0_uri}, {"uri": c1_uri}]},
            )
            _sota_sync(client_n)
            client_n.drain_events(0.3)
            cleared_close = _sota_push_diags_for_uri(client_n, c0_uri, timeout=1.0, after_index=after_close)
            _assert(cleared_close == [], f"expected c0_uri diagnostics cleared on notebook didClose, got: {cleared_close}")

            spurious = [u for u, _ in client_n.diag_events if u.startswith("mo-notebook://")]
            _assert(
                not spurious,
                f"spurious synthetic mo-notebook:// publishDiagnostics emitted: {spurious}",
            )
        finally:
            _assert(client_n.shutdown() == 0, "notebook hygiene session exit != 0")

    print("[PASS] test_sota_lifecycle_ws_b")


def test_sota_hierarchy_ws_c() -> None:
    with tempfile.TemporaryDirectory(prefix="mo_lsp_hier_") as td:
        td_path = Path(td)
        ws = td_path / "ws"
        cache_dir = _sota_shared_cache_dir()
        ws.mkdir()
        has_std = _sota_has_repo_std_mojoc()
        leaf_txt = "# hierarchy comment\ndef helper_fn(x: Int) -> Int:\n    return x + len(\"ab\")\n"
        mid_txt = "from leaf import helper_fn\ndef mid_fn(x: Int) -> Int:\n    return helper_fn(x) + 1\n"
        top_txt = "from mid import mid_fn\ndef caller_fn(x: Int) -> Int:\n    return mid_fn(x) * 2\n"
        shapes_txt = (
            "trait Shape:\n"
            "    def area(self) -> Int: ...\n"
            "trait SubShape(Shape):\n"
            "    def label(self) -> String: ...\n"
            "struct Circle(Shape):\n"
            "    var r: Int\n"
            "    def area(self) -> Int:\n"
            "        return self.r * self.r\n"
            "enum Color:\n"
            "    case Red\n"
            "    case Green\n"
        )
        rects_txt = (
            "from shapes import Shape, SubShape\n"
            "struct Rect(SubShape):\n"
            "    var w: Int\n"
            "    def area(self) -> Int:\n"
            "        return self.w\n"
            "    def label(self) -> String:\n"
            "        return \"rect\"\n"
            "struct PlainBox(Copyable, Movable):\n"
            "    var n: Int\n"
        )
        leaf_p, mid_p, top_p = ws / "leaf.mojo", ws / "mid.mojo", ws / "top.mojo"
        shapes_p, rects_p = ws / "shapes.mojo", ws / "rects.mojo"
        for p, t in ((leaf_p, leaf_txt), (mid_p, mid_txt), (top_p, top_txt), (shapes_p, shapes_txt), (rects_p, rects_txt)):
            p.write_text(t, encoding="utf-8")

        client = _SotaLspClient(
            "mo-lsp",
            [str(DEFAULT_V4_BIN), "--cache-dir", str(cache_dir)],
            os.environ.copy(),
            ws,
        )
        try:
            client.initialize_custom(
                _sota_modern_init_params(workspace_folders=[{"uri": ws.as_uri(), "name": "hier"}]),
                timeout=60.0,
            )
            for p, t in ((leaf_p, leaf_txt), (mid_p, mid_txt), (top_p, top_txt), (shapes_p, shapes_txt), (rects_p, rects_txt)):
                _sota_open_doc(client, p.as_uri(), t)
            _sota_sync(client)

            # Negative: comment position returns None / []
            neg_ch = client.request("textDocument/prepareCallHierarchy", {"textDocument": {"uri": leaf_p.as_uri()}, "position": {"line": 0, "character": 3}})
            _assert("error" not in neg_ch and neg_ch.get("result") in (None, []), f"prepareCallHierarchy on comment must be empty: {neg_ch}")
            neg_th = client.request("textDocument/prepareTypeHierarchy", {"textDocument": {"uri": leaf_p.as_uri()}, "position": {"line": 0, "character": 3}})
            _assert("error" not in neg_th and neg_th.get("result") in (None, []), f"prepareTypeHierarchy on comment must be empty: {neg_th}")

            # Call Hierarchy
            mid_pos = _find_pos(mid_txt, "mid_fn(")
            prep = client.request("textDocument/prepareCallHierarchy", {"textDocument": {"uri": mid_p.as_uri()}, "position": mid_pos})
            items = prep.get("result") or []
            _assert(isinstance(items, list), f"prepareCallHierarchy expected list: {prep}")
            mid_item = _sota_first_or_fail(items, lambda it: it.get("name") == "mid_fn", f"prepareCallHierarchy missing mid_fn: {prep}")

            inc = client.request("callHierarchy/incomingCalls", {"item": mid_item})
            inc_list = inc.get("result") or []
            _assert(
                any(
                    (c.get("from") or {}).get("name") == "caller_fn"
                    and str((c.get("from") or {}).get("uri") or "").endswith("top.mojo")
                    and len(c.get("fromRanges") or []) >= 1
                    for c in inc_list
                ),
                f"incomingCalls missing caller_fn from top.mojo: {inc}",
            )

            out = client.request("callHierarchy/outgoingCalls", {"item": mid_item})
            out_list = out.get("result") or []
            _assert(
                any(
                    (c.get("to") or {}).get("name") == "helper_fn"
                    and str((c.get("to") or {}).get("uri") or "").endswith("leaf.mojo")
                    and len(c.get("fromRanges") or []) >= 1
                    for c in out_list
                ),
                f"outgoingCalls missing helper_fn in leaf.mojo: {out}",
            )

            if has_std:
                hp = client.request("textDocument/prepareCallHierarchy", {"textDocument": {"uri": leaf_p.as_uri()}, "position": _find_pos(leaf_txt, "helper_fn(")})
                h_item = _sota_first_or_fail(hp.get("result") or [], lambda it: it.get("name") == "helper_fn", f"prepareCallHierarchy missing helper_fn: {hp}")
                h_out = client.request("callHierarchy/outgoingCalls", {"item": h_item})
                mojoc_targets = [
                    c["to"] for c in (h_out.get("result") or []) if str((c.get("to") or {}).get("uri") or "").startswith("mojoc://")
                ]
                _assert(len(mojoc_targets) >= 1, f"expected outgoing mojoc:// stdlib callee (len): {h_out}")
                mojoc_out = client.request("callHierarchy/outgoingCalls", {"item": mojoc_targets[0]})
                _assert(mojoc_out.get("result") == [], f"outgoingCalls on mojoc:// item must return []: {mojoc_out}")

            # Type Hierarchy (structs, traits, subtraits, enum, stdlib traits)
            t_circ = client.request("textDocument/prepareTypeHierarchy", {"textDocument": {"uri": shapes_p.as_uri()}, "position": _find_pos(shapes_txt, "Circle(")})
            circ_item = _sota_first_or_fail(t_circ.get("result") or [], lambda it: it.get("name") == "Circle", f"prepareTypeHierarchy missing Circle: {t_circ}")
            circ_sup = client.request("typeHierarchy/supertypes", {"item": circ_item}).get("result") or []
            _assert(any(it.get("name") == "Shape" for it in circ_sup), f"Circle supertypes missing Shape: {circ_sup}")

            t_enum = client.request("textDocument/prepareTypeHierarchy", {"textDocument": {"uri": shapes_p.as_uri()}, "position": _find_pos(shapes_txt, "Color:")})
            _ = _sota_first_or_fail(t_enum.get("result") or [], lambda it: it.get("name") == "Color", f"prepareTypeHierarchy missing enum Color: {t_enum}")

            t_rect = client.request("textDocument/prepareTypeHierarchy", {"textDocument": {"uri": rects_p.as_uri()}, "position": _find_pos(rects_txt, "Rect(")})
            rect_item = _sota_first_or_fail(t_rect.get("result") or [], lambda it: it.get("name") == "Rect", f"prepareTypeHierarchy missing Rect: {t_rect}")
            rect_sup = client.request("typeHierarchy/supertypes", {"item": rect_item}).get("result") or []
            _assert(any(it.get("name") == "SubShape" for it in rect_sup), f"Rect supertypes missing SubShape: {rect_sup}")

            t_sub = client.request("textDocument/prepareTypeHierarchy", {"textDocument": {"uri": shapes_p.as_uri()}, "position": _find_pos(shapes_txt, "SubShape(")})
            sub_item = _sota_first_or_fail(t_sub.get("result") or [], lambda it: it.get("name") == "SubShape", f"prepareTypeHierarchy missing SubShape: {t_sub}")
            sub_sup = client.request("typeHierarchy/supertypes", {"item": sub_item}).get("result") or []
            sub_sub = client.request("typeHierarchy/subtypes", {"item": sub_item}).get("result") or []
            _assert(any(it.get("name") == "Shape" for it in sub_sup), f"SubShape supertypes missing Shape: {sub_sup}")
            _assert(
                any(it.get("name") == "Rect" and str(it.get("uri") or "").endswith("rects.mojo") for it in sub_sub),
                f"SubShape subtypes missing cross-file Rect: {sub_sub}",
            )

            t_shape = client.request("textDocument/prepareTypeHierarchy", {"textDocument": {"uri": shapes_p.as_uri()}, "position": _find_pos(shapes_txt, "Shape:")})
            shape_item = _sota_first_or_fail(t_shape.get("result") or [], lambda it: it.get("name") == "Shape", f"prepareTypeHierarchy missing Shape: {t_shape}")
            shape_sub = client.request("typeHierarchy/subtypes", {"item": shape_item}).get("result") or []
            shape_sub_names = {it.get("name") for it in shape_sub}
            _assert({"Circle", "SubShape"}.issubset(shape_sub_names), f"Shape subtypes missing Circle/SubShape: {shape_sub}")

            if has_std:
                t_pb = client.request("textDocument/prepareTypeHierarchy", {"textDocument": {"uri": rects_p.as_uri()}, "position": _find_pos(rects_txt, "PlainBox(")})
                pb_item = _sota_first_or_fail(t_pb.get("result") or [], lambda it: it.get("name") == "PlainBox", f"prepareTypeHierarchy missing PlainBox: {t_pb}")
                pb_sup = client.request("typeHierarchy/supertypes", {"item": pb_item}).get("result") or []
                std_traits = [it for it in pb_sup if it.get("name") in {"Copyable", "Movable"}]
                _assert(len(std_traits) >= 1, f"PlainBox supertypes missing stdlib Copyable/Movable: {pb_sup}")
                trait_sub = client.request("typeHierarchy/subtypes", {"item": std_traits[0]})
                _assert(
                    "error" not in trait_sub and isinstance(trait_sub.get("result"), list),
                    f"typeHierarchy/subtypes on stdlib trait failed: {trait_sub}",
                )
                trait_sub_names = {it.get("name") for it in trait_sub["result"]}
                _assert(
                    "PlainBox" in trait_sub_names,
                    f"typeHierarchy/subtypes on stdlib {std_traits[0].get('name')} must include workspace PlainBox: {trait_sub['result']}",
                )
        finally:
            _assert(client.shutdown() == 0, "hierarchy session exit != 0")

    print("[PASS] test_sota_hierarchy_ws_c")


def test_sota_codelens_links_formatting_linked_ws_c() -> None:
    with tempfile.TemporaryDirectory(prefix="mo_lsp_wsc_") as td:
        td_path = Path(td)
        ws = td_path / "ws"
        cache_dir = _sota_shared_cache_dir()
        ws.mkdir()
        has_std = _sota_has_repo_std_mojoc()
        helper_p = ws / "helper_mod.mojo"
        helper_txt = "def hval() -> Int:\n    return 7\n"
        helper_p.write_text(helper_txt, encoding="utf-8")

        lens_txt = (
            "# Docs: https://docs.modular.com/mojo/manual and http://example.org/spec\n"
            "from std.os import getenv\n"
            "from helper_mod import hval\n"
            "trait Drawable:\n"
            "    def draw(self) -> Int: ...\n"
            "struct Canvas(Drawable):\n"
            "    var w: Int\n"
            "    def draw(self) -> Int:\n"
            "        return self.w\n"
            "def lens_helper() -> Int:\n"
            "    \"\"\"See https://example.org/docstring for details.\"\"\"\n"
            "    return hval()\n"
            "def test_canvas():\n"
            "    _ = lens_helper()\n"
            "def main():\n"
            "    _ = lens_helper()\n"
        )
        lens_p = ws / "lens_links.mojo"
        lens_p.write_text(lens_txt, encoding="utf-8")

        fmt_p = ws / "fmt_demo.mojo"
        unfmt_txt = "def add( a:Int,b:Int )->Int:\n  return  a+b"
        fmt_p.write_text(unfmt_txt, encoding="utf-8")

        range_p = ws / "range_fmt.mojo"
        range_txt = (
            "def first_fn( x:Int )->Int:\n"
            "  return  x\n"
            "\n"
            "def second_fn( y:Int )->Int:\n"
            "  return  y\n"
        )
        range_p.write_text(range_txt, encoding="utf-8")

        broken_p = ws / "broken_fmt.mojo"
        broken_txt = "def broken(((:\n    var x = \n    return 1\n"
        broken_p.write_text(broken_txt, encoding="utf-8")

        linked_p = ws / "linked.mojo"
        linked_txt = (
            "struct Alpha:\n"
            "    var count: Int\n"
            "    def inc(mut self, step: Int) -> Int:\n"
            "        var total = self.count + step\n"
            "        self.count = total\n"
            "        return total + step\n"
            "def sibling():\n"
            "    var total = 999\n"
            "    var step = 888\n"
            "    _ = total + step\n"
            "struct Beta:\n"
            "    var count: Int\n"
            "    def reset(mut self):\n"
            "        self.count = 0\n"
        )
        linked_p.write_text(linked_txt, encoding="utf-8")

        client = _SotaLspClient(
            "mo-lsp",
            [str(DEFAULT_V4_BIN), "--cache-dir", str(cache_dir)],
            os.environ.copy(),
            ws,
        )
        try:
            client.initialize_custom(
                _sota_modern_init_params(workspace_folders=[{"uri": ws.as_uri(), "name": "wsc"}]),
                timeout=60.0,
            )
            for p, t in (
                (helper_p, helper_txt),
                (lens_p, lens_txt),
                (fmt_p, unfmt_txt),
                (range_p, range_txt),
                (broken_p, broken_txt),
                (linked_p, linked_txt),
            ):
                _sota_open_doc(client, p.as_uri(), t)
            _sota_sync(client)

            # 1. Code Lens (ref/impl lenses arrive unresolved before codeLens/resolve) + toggle off
            cl_resp = client.request("textDocument/codeLens", {"textDocument": {"uri": lens_p.as_uri()}})
            lenses = cl_resp.get("result") or []
            _assert(isinstance(lenses, list) and len(lenses) >= 5, f"expected >=5 lenses (trait/struct/def/test/main): {cl_resp}")
            main_ln = _find_pos(lens_txt, "def main():")["line"]
            test_ln = _find_pos(lens_txt, "def test_canvas():")["line"]
            unresolved_count = 0
            resolved_titles: list[str] = []
            for ln in lenses:
                ln_line = int(((ln.get("range") or {}).get("start") or {}).get("line", -1))
                if ln_line not in {main_ln, test_ln}:
                    _assert(
                        not ln.get("command"),
                        f"non-runnable ref/impl lens must arrive unresolved before codeLens/resolve: {ln}",
                    )
                if ln.get("command"):
                    resolved_titles.append(str(ln["command"].get("title") or ""))
                else:
                    unresolved_count += 1
                    rln = client.request("codeLens/resolve", ln, timeout=15.0).get("result") or {}
                    cmd = rln.get("command") or {}
                    _assert(isinstance(cmd.get("title"), str) and len(cmd["title"]) > 0, f"codeLens/resolve missing title: {rln}")
                    resolved_titles.append(cmd["title"])
            _assert(unresolved_count >= 3, f"expected >=3 unresolved lenses exercising codeLens/resolve, got {unresolved_count}: {lenses}")
            joined = " | ".join(resolved_titles).lower()
            _assert("implementation" in joined, f"expected implementation count lens: {resolved_titles}")
            _assert("reference" in joined, f"expected reference count lens: {resolved_titles}")
            _assert("run" in joined, f"expected runnable lens for main/test_*: {resolved_titles}")

            client.notify("workspace/didChangeConfiguration", {"settings": {"codeLens": {"enabled": False}}})
            _sota_sync(client)
            cl_off = client.request("textDocument/codeLens", {"textDocument": {"uri": lens_p.as_uri()}})
            _assert(cl_off.get("result") == [], f"codeLens.enabled=false must return []: {cl_off}")
            client.notify("workspace/didChangeConfiguration", {"settings": {"codeLens": {"enabled": True}}})
            _sota_sync(client)

            # 2. Document Links (local file://, stdlib mojoc://, comment & docstring URLs)
            dl_resp = client.request("textDocument/documentLink", {"textDocument": {"uri": lens_p.as_uri()}})
            links = dl_resp.get("result") or []
            targets = [str(lk.get("target") or "") for lk in links if isinstance(lk, dict)]
            _assert(any(t.endswith("helper_mod.mojo") and t.startswith("file://") for t in targets), f"missing local file:// link: {targets}")
            _assert("https://docs.modular.com/mojo/manual" in targets, f"missing https:// URL link: {targets}")
            _assert("http://example.org/spec" in targets, f"missing http:// URL link: {targets}")
            _assert("https://example.org/docstring" in targets, f"missing docstring URL link: {targets}")
            if has_std:
                _assert(any(t.startswith("mojoc://") for t in targets), f"missing stdlib mojoc:// import link: {targets}")

            # 3. Formatting, idempotency, rangeFormatting, parse-error safety
            fmt_opts = {"tabSize": 4, "insertSpaces": True, "insertFinalNewline": True}
            fmt_resp = client.request("textDocument/formatting", {"textDocument": {"uri": fmt_p.as_uri()}, "options": fmt_opts}, timeout=20.0)
            _assert("error" not in fmt_resp and "_error" not in fmt_resp, f"formatting error: {fmt_resp}")
            fmt_edits = fmt_resp.get("result") or []
            _assert(isinstance(fmt_edits, list) and len(fmt_edits) >= 1, f"expected formatting edits for unformatted code: {fmt_resp}")
            formatted = _sota_apply_text_edits(unfmt_txt, fmt_edits)
            _assert(formatted.endswith("\n"), f"expected final newline after formatting: {formatted!r}")
            _assert("    return " in formatted, f"expected 4-space indent after formatting: {formatted!r}")
            _sota_change_doc_full(client, fmt_p.as_uri(), formatted, version=2)
            _sota_sync(client)
            fmt_again = client.request("textDocument/formatting", {"textDocument": {"uri": fmt_p.as_uri()}, "options": fmt_opts}, timeout=20.0)
            _assert(fmt_again.get("result") == [], f"formatted file must be idempotent ([]): {fmt_again}")

            rf_resp = client.request(
                "textDocument/rangeFormatting",
                {
                    "textDocument": {"uri": range_p.as_uri()},
                    "range": {"start": {"line": 3, "character": 0}, "end": {"line": 4, "character": 12}},
                    "options": fmt_opts,
                },
                timeout=20.0,
            )
            _assert("error" not in rf_resp and "_error" not in rf_resp, f"rangeFormatting error: {rf_resp}")
            rf_edits = rf_resp.get("result") or []
            _assert(isinstance(rf_edits, list) and len(rf_edits) >= 1, f"expected non-empty rangeFormatting edits for unformatted second_fn: {rf_resp}")
            for ed in rf_edits:
                st_ln = ed["range"]["start"]["line"]
                en_pos = ed["range"]["end"]
                _assert(
                    st_ln >= 3 and (en_pos["line"] < 5 or (en_pos["line"] == 5 and en_pos["character"] == 0)),
                    f"rangeFormatting edit escaped requested range: {ed}",
                )
            r_applied = _sota_apply_text_edits(range_txt, rf_edits)
            _assert(r_applied.splitlines()[0] == "def first_fn( x:Int )->Int:", f"rangeFormatting mutated line 0: {r_applied!r}")
            _assert(
                r_applied.splitlines()[4].startswith("    return "),
                f"rangeFormatting did not indent second_fn body to 4 spaces: {r_applied!r}",
            )

            brk_resp = client.request("textDocument/formatting", {"textDocument": {"uri": broken_p.as_uri()}, "options": fmt_opts}, timeout=20.0)
            _assert("_error" not in brk_resp, f"broken formatting crashed server: {brk_resp}")
            if "error" in brk_resp:
                _assert((brk_resp["error"] or {}).get("code") != -32603, f"broken formatting returned internal error -32603: {brk_resp}")
            else:
                _assert(brk_resp.get("result") in ([], None), f"broken syntax must not emit destructive edits: {brk_resp}")
            brk_rf = client.request(
                "textDocument/rangeFormatting",
                {
                    "textDocument": {"uri": broken_p.as_uri()},
                    "range": {"start": {"line": 0, "character": 0}, "end": {"line": 2, "character": 12}},
                    "options": fmt_opts,
                },
                timeout=20.0,
            )
            _assert("_error" not in brk_rf, f"broken rangeFormatting crashed server: {brk_rf}")
            if "error" in brk_rf:
                _assert((brk_rf["error"] or {}).get("code") != -32603, f"broken rangeFormatting returned internal error -32603: {brk_rf}")
            else:
                _assert(brk_rf.get("result") in ([], None), f"broken syntax rangeFormatting must not emit destructive edits: {brk_rf}")
            _sota_sync(client)

            # 4. onTypeFormatting: "\n" for all 9 headers (incl. trait) + ":" dedent for all 5 clauses
            ot_p = ws / "ontype.mojo"
            nl_headers = [
                "def f():",
                "if x:",
                "struct S:",
                "trait T:",
                "for i in xs:",
                "while c:",
                "match v:",
                "try:",
                "with x:",
            ]
            for idx, hdr in enumerate(nl_headers):
                ot_txt = f"{hdr}\n\n"
                if idx == 0:
                    _sota_open_doc(client, ot_p.as_uri(), ot_txt, version=1)
                else:
                    _sota_change_doc_full(client, ot_p.as_uri(), ot_txt, version=idx + 1)
                ot_resp = client.request(
                    "textDocument/onTypeFormatting",
                    {
                        "textDocument": {"uri": ot_p.as_uri()},
                        "position": {"line": 1, "character": 0},
                        "ch": "\n",
                        "options": {"tabSize": 4, "insertSpaces": True},
                    },
                )
                ot_edits = ot_resp.get("result") or []
                ot_after = _sota_apply_text_edits(ot_txt, ot_edits)
                _assert(
                    ot_after.splitlines()[1] == "    ",
                    f"onTypeFormatting '\\n' after {hdr!r} expected 4 spaces, got {ot_after!r} edits={ot_edits}",
                )

            # Respect tabSize=2 / insertSpaces=False
            _sota_change_doc_full(client, ot_p.as_uri(), "def f():\n\n", version=20)
            ot_2sp = client.request(
                "textDocument/onTypeFormatting",
                {"textDocument": {"uri": ot_p.as_uri()}, "position": {"line": 1, "character": 0}, "ch": "\n", "options": {"tabSize": 2, "insertSpaces": True}},
            )
            _assert(_sota_apply_text_edits("def f():\n\n", ot_2sp.get("result") or []).splitlines()[1] == "  ", f"tabSize=2 failed: {ot_2sp}")
            ot_tab = client.request(
                "textDocument/onTypeFormatting",
                {"textDocument": {"uri": ot_p.as_uri()}, "position": {"line": 1, "character": 0}, "ch": "\n", "options": {"tabSize": 4, "insertSpaces": False}},
            )
            _assert(_sota_apply_text_edits("def f():\n\n", ot_tab.get("result") or []).splitlines()[1] == "\t", f"insertSpaces=False failed: {ot_tab}")

            dedent_cases = [
                ("def g(x: Int):\n    if x > 0:\n        pass\n        elif x == 0:\n", "        elif x == 0:", "    elif x == 0:"),
                ("def g(x: Int):\n    if x > 0:\n        pass\n        else:\n", "        else:", "    else:"),
                ("def g():\n    try:\n        pass\n        except:\n", "        except:", "    except:"),
                ("def g():\n    try:\n        pass\n        finally:\n", "        finally:", "    finally:"),
                ("def g(v: Int):\n    match v:\n        case 1:\n            pass\n            case _:\n", "            case _:", "        case _:"),
            ]
            for idx, (src_d, cur_line, expected_line) in enumerate(dedent_cases, start=30):
                _sota_change_doc_full(client, ot_p.as_uri(), src_d, version=idx)
                cpos = _sota_pos_after_u16(src_d, cur_line)
                d_resp = client.request(
                    "textDocument/onTypeFormatting",
                    {"textDocument": {"uri": ot_p.as_uri()}, "position": cpos, "ch": ":", "options": {"tabSize": 4, "insertSpaces": True}},
                )
                d_after = _sota_apply_text_edits(src_d, d_resp.get("result") or [])
                _assert(
                    d_after.splitlines()[cpos["line"]] == expected_line,
                    f"onTypeFormatting ':' dedent failed for {cur_line!r}: got {d_after.splitlines()[cpos['line']]!r} expected {expected_line!r}",
                )

            # 5. Linked Editing Ranges (local, param, self.<field> — zero leakage)
            def _ler_lines(needle: str) -> tuple[list[int], dict[str, Any]]:
                pos = _find_pos(linked_txt, needle)
                resp = client.request("textDocument/linkedEditingRange", {"textDocument": {"uri": linked_p.as_uri()}, "position": pos})
                res = resp.get("result") or {}
                if res.get("wordPattern"):
                    re.compile(res["wordPattern"])
                return sorted(r["start"]["line"] for r in (res.get("ranges") or [])), resp

            tot_lines, tot_resp = _ler_lines("total = self.count")
            _assert(tot_lines == [3, 4, 5], f"linkedEditingRange local 'total' leaked or missed: {tot_lines} {tot_resp}")
            step_lines, step_resp = _ler_lines("step: Int")
            _assert(step_lines == [2, 3, 5], f"linkedEditingRange param 'step' leaked or missed: {step_lines} {step_resp}")
            fld_base = _find_pos(linked_txt, "self.count + step")
            fld_pos = {"line": fld_base["line"], "character": fld_base["character"] + 5}
            fld_resp = client.request("textDocument/linkedEditingRange", {"textDocument": {"uri": linked_p.as_uri()}, "position": fld_pos})
            fld_res = fld_resp.get("result") or {}
            if fld_res.get("wordPattern"):
                re.compile(fld_res["wordPattern"])
            fld_lns = sorted(r["start"]["line"] for r in (fld_res.get("ranges") or []))
            _assert(fld_lns == [1, 3, 4], f"linkedEditingRange self.count leaked into Beta or missed: {fld_lns} {fld_res} {fld_resp}")
        finally:
            _assert(client.shutdown() == 0, "ws C session exit != 0")

        # 6. Lossless CST-fallback formatting (empty PATH dir without mblack/mojo and no workspace .pixi/bin)
        empty_path_dir = td_path / "empty_path"
        empty_path_dir.mkdir()
        cst_env = _sota_scrub_mojo_env()
        cst_env["PATH"] = str(empty_path_dir)
        cst_ws = td_path / "cst_ws"
        cst_ws.mkdir()
        cst_src = "def cst_add(a: Int) -> Int:\n  return a   "
        cst_p = cst_ws / "cst_fmt.mojo"
        cst_p.write_text(cst_src, encoding="utf-8")
        cl_cst = _SotaLspClient(
            "mo-lsp",
            [str(DEFAULT_V4_BIN), "--disable-prebuilt-packages"],
            cst_env,
            cst_ws,
        )
        try:
            cl_cst.initialize_custom(_sota_modern_init_params(workspace_folders=[{"uri": cst_ws.as_uri(), "name": "cst"}]))
            _sota_open_doc(cl_cst, cst_p.as_uri(), cst_src)
            _sota_sync(cl_cst)
            cst_opts = {"tabSize": 4, "insertSpaces": True, "insertFinalNewline": True, "trimTrailingWhitespace": True}
            cst_resp = cl_cst.request("textDocument/formatting", {"textDocument": {"uri": cst_p.as_uri()}, "options": cst_opts}, timeout=15.0)
            _assert("error" not in cst_resp and "_error" not in cst_resp, f"CST fallback formatting error: {cst_resp}")
            cst_eds = cst_resp.get("result") or []
            _assert(isinstance(cst_eds, list) and len(cst_eds) >= 1, f"CST fallback must emit formatting edits: {cst_resp}")
            cst_after = _sota_apply_text_edits(cst_src, cst_eds)
            _assert(cst_after.endswith("\n"), f"CST fallback missing final newline: {cst_after!r}")
            _assert("    return a\n" in cst_after, f"CST fallback failed indent/trim: {cst_after!r}")
            _sota_change_doc_full(cl_cst, cst_p.as_uri(), cst_after, version=2)
            _sota_sync(cl_cst)
            cst_again = cl_cst.request("textDocument/formatting", {"textDocument": {"uri": cst_p.as_uri()}, "options": cst_opts}, timeout=15.0)
            _assert(cst_again.get("result") == [], f"CST fallback formatting must be idempotent: {cst_again}")
        finally:
            _assert(cl_cst.shutdown() == 0, "CST fallback session exit != 0")

    print("[PASS] test_sota_codelens_links_formatting_linked_ws_c")


def test_sota_completions_ws_d() -> None:
    with tempfile.TemporaryDirectory(prefix="mo_lsp_comp_d_") as td:
        ws = Path(td)
        (ws / "pkg").mkdir()
        (ws / "mod_a.mojo").write_text("def mod_alpha_fn() -> Int:\n    return 1\nstruct ModAlphaType:\n    var x: Int\n", encoding="utf-8")
        (ws / "pkg" / "__init__.mojo").write_text("", encoding="utf-8")
        (ws / "pkg" / "sub_a.mojo").write_text("def pkg_sub_fn() -> Int:\n    return 2\n", encoding="utf-8")
        (ws / "auto_src.mojo").write_text(
            "def auto_existing() -> Int:\n    return 3\n"
            "def UniqueAutoImportHelper() -> Int:\n    return 7\n",
            encoding="utf-8",
        )

        p8_direct_txt = "import mod_a\ndef f():\n    _ = mod_a.\n"
        p8_alias_txt = "import mod_a as ma\ndef f():\n    _ = ma.\n"
        p8_dotted_txt = "import pkg.sub_a\ndef f():\n    _ = pkg.sub_a.\n"
        snip_txt = (
            "def take_pair(first: Int, second: String) -> Int:\n"
            "    return first\n"
            "def use_snip():\n"
            "    _ = take_pa\n"
            "    _ = take_pa(1, \"x\")\n"
            "\n"
        )
        kw_txt = "def"
        postfix_txt = (
            "def use_pf(val: Int, flag: Bool, msg: String):\n"
            "    val.var\n"
            "    val.print\n"
            "    val.return\n"
            "    flag.not\n"
            "    flag.if\n"
            "    msg.len\n"
        )
        auto_txt = "def use_auto():\n    _ = U\n    _ = Un\n    _ = Uni\n"
        auto_merge_txt = "from auto_src import auto_existing\ndef use_merge():\n    _ = auto_existing()\n    _ = Uni\n"
        fuzzy_txt = (
            "struct ResolverContext:\n"
            "    var x: Int\n"
            "def rctx() -> Int:\n"
            "    return 1\n"
            "def run_check_text() -> Int:\n"
            "    return 2\n"
            "def xarbcytzxm() -> Int:\n"
            "    return 3\n"
            "def use_fz():\n"
            "    _ = rctx\n"
        )
        dep_txt = (
            "@deprecated(\"old api\", use=modern_helper)\n"
            "def legacy_helper() -> Int:\n"
            "    return 1\n"
            "def modern_helper() -> Int:\n"
            "    return 2\n"
            "def use_dep():\n"
            "    _ = legacy_h\n"
        )

        files = {
            "p8_direct.mojo": p8_direct_txt,
            "p8_alias.mojo": p8_alias_txt,
            "p8_dotted.mojo": p8_dotted_txt,
            "snip.mojo": snip_txt,
            "kw.mojo": kw_txt,
            "postfix.mojo": postfix_txt,
            "auto.mojo": auto_txt,
            "auto_merge.mojo": auto_merge_txt,
            "fuzzy.mojo": fuzzy_txt,
            "dep.mojo": dep_txt,
        }
        for name, txt in files.items():
            (ws / name).write_text(txt, encoding="utf-8")

        client = _SotaLspClient("mo-lsp", [str(DEFAULT_V4_BIN), "--disable-prebuilt-packages", "-I", str(ws)], os.environ.copy(), ws)
        try:
            client.initialize_custom(_sota_modern_init_params(workspace_folders=[{"uri": ws.as_uri(), "name": "wsd"}]))
            for name, txt in files.items():
                _sota_open_doc(client, (ws / name).as_uri(), txt)
            _sota_sync(client)

            # 1. P8 workspace module-member completion
            for fname, txt, trigger, expected in (
                ("p8_direct.mojo", p8_direct_txt, "mod_a.", {"mod_alpha_fn", "ModAlphaType"}),
                ("p8_alias.mojo", p8_alias_txt, "ma.", {"mod_alpha_fn", "ModAlphaType"}),
                ("p8_dotted.mojo", p8_dotted_txt, "pkg.sub_a.", {"pkg_sub_fn"}),
            ):
                comp = client.request("textDocument/completion", {"textDocument": {"uri": (ws / fname).as_uri()}, "position": _sota_pos_after_u16(txt, trigger)})
                labels = _completion_labels(comp)
                _assert(expected.issubset(labels), f"P8 {fname} missing {expected} in {sorted(labels)[:25]}")

            # 2. Snippets (snippetSupport=True) + commitCharacters
            sn_uri = (ws / "snip.mojo").as_uri()
            c_no_paren = _sota_completion_items(
                client.request("textDocument/completion", {"textDocument": {"uri": sn_uri}, "position": _sota_pos_after_u16(snip_txt, "_ = take_pa")})
            )
            tp_no = _sota_first_or_fail(
                c_no_paren,
                lambda it: it.get("label") == "take_pair",
                f"missing take_pair completion: {[i.get('label') for i in c_no_paren[:20]]}",
            )
            _assert(
                tp_no.get("insertTextFormat") == 2 and ("$1" in str(tp_no.get("insertText") or "") or "$0" in str(tp_no.get("insertText") or "")),
                f"callable snippet expected insertTextFormat=2 with tabstop: {tp_no}",
            )
            cc = tp_no.get("commitCharacters")
            _assert(
                isinstance(cc, list) and len(cc) >= 1 and all(isinstance(ch, str) and len(ch) == 1 for ch in cc),
                f"expected non-empty commitCharacters when commitCharactersSupport=True: {tp_no}",
            )

            c_with_paren = _sota_completion_items(
                client.request("textDocument/completion", {"textDocument": {"uri": sn_uri}, "position": _sota_pos_after_u16(snip_txt, "_ = take_pa", occurrence=1)})
            )
            tp_yes = _sota_first_or_fail(
                c_with_paren,
                lambda it: it.get("label") == "take_pair",
                "missing take_pair before existing '('",
            )
            tp_yes_te_new = str(((tp_yes.get("textEdit") or {}).get("newText")) or "")
            _assert(
                tp_yes.get("insertTextFormat") != 2
                and "(" not in str(tp_yes.get("insertText") or "")
                and "(" not in tp_yes_te_new,
                f"callable completion before existing '(' must skip snippet paren expansion: {tp_yes}",
            )

            kw_uri = (ws / "kw.mojo").as_uri()
            for idx, kw in enumerate(("def", "struct", "trait", "match", "for", "if"), start=2):
                _sota_change_doc_full(client, kw_uri, kw, version=idx)
                kw_items = _sota_completion_items(
                    client.request("textDocument/completion", {"textDocument": {"uri": kw_uri}, "position": {"line": 0, "character": len(kw)}})
                )
                _assert(
                    any(it.get("insertTextFormat") == 2 and kw in str(it.get("label") or "") for it in kw_items),
                    f"expected snippet item (insertTextFormat=2) for keyword {kw!r}: {kw_items[:8]}",
                )

            # 3. Postfix completions (.var, .print, .return, .not, .if, .len)
            pf_uri = (ws / "postfix.mojo").as_uri()
            for needle, expected_frag in (
                ("val.var", "var "),
                ("val.print", "print(val)"),
                ("val.return", "return val"),
                ("flag.not", "not flag"),
                ("flag.if", "if flag"),
                ("msg.len", "len(msg)"),
            ):
                pf_pos = _sota_pos_after_u16(postfix_txt, needle)
                pf_items = _sota_completion_items(
                    client.request("textDocument/completion", {"textDocument": {"uri": pf_uri}, "position": pf_pos})
                )
                suf = needle.split(".", 1)[1]
                pf = next((it for it in pf_items if suf in str(it.get("label") or "") and isinstance(it.get("additionalTextEdits"), list) and len(it["additionalTextEdits"]) >= 1), None)
                _assert(pf is not None, f"missing postfix {needle} with additionalTextEdits: {[i.get('label') for i in pf_items[:15]]}")
                applied = _sota_apply_completion_item(postfix_txt, pf, cursor_pos=pf_pos)
                _assert(expected_frag in applied, f"postfix {needle} edit did not produce {expected_frag!r}:\n{applied}")
                if needle == "val.var":
                    _assert(
                        re.search(r"var\s+(?:\w+|\$\{\d+:[^}]+\}|\$\d+)\s*=\s*val\b", applied) is not None,
                        f"postfix .var must preserve 'val' on RHS:\n{applied}",
                    )

            # 4. Auto-import completions (prefix < 2 suppressed; exact boundary len 2 & len 3 emitted; merge into existing import)
            auto_uri = (ws / "auto.mojo").as_uri()
            a1_resp = client.request("textDocument/completion", {"textDocument": {"uri": auto_uri}, "position": _sota_pos_after_u16(auto_txt, "_ = U")})
            _assert("error" not in a1_resp and "_error" not in a1_resp, f"auto-import <2 completion error: {a1_resp}")
            a1_items = _sota_completion_items(a1_resp)
            _assert(
                all(it.get("label") != "UniqueAutoImportHelper" for it in a1_items),
                f"auto-import must NOT fire for 1-char prefix: {a1_items[:10]}",
            )
            a2_items = _sota_completion_items(
                client.request("textDocument/completion", {"textDocument": {"uri": auto_uri}, "position": _sota_pos_after_u16(auto_txt, "_ = Un")})
            )
            ai2 = _sota_first_or_fail(
                a2_items,
                lambda it: it.get("label") == "UniqueAutoImportHelper",
                f"auto-import missing UniqueAutoImportHelper at exact 2-char prefix boundary 'Un': {[i.get('label') for i in a2_items[:20]]}",
            )
            _assert("from " in str((ai2.get("labelDetails") or {}).get("description") or ""), f"auto-import len=2 missing 'from ': {ai2}")
            _assert(isinstance(ai2.get("additionalTextEdits"), list) and len(ai2["additionalTextEdits"]) >= 1, f"auto-import len=2 missing additionalTextEdits: {ai2}")

            a3_items = _sota_completion_items(
                client.request("textDocument/completion", {"textDocument": {"uri": auto_uri}, "position": _sota_pos_after_u16(auto_txt, "_ = Uni")})
            )
            ai = _sota_first_or_fail(
                a3_items,
                lambda it: it.get("label") == "UniqueAutoImportHelper",
                f"auto-import missing UniqueAutoImportHelper for 3-char prefix: {[i.get('label') for i in a3_items[:20]]}",
            )
            desc = str((ai.get("labelDetails") or {}).get("description") or "")
            _assert("from " in desc, f"auto-import labelDetails.description must contain 'from ': {ai}")
            _assert(isinstance(ai.get("additionalTextEdits"), list) and len(ai["additionalTextEdits"]) >= 1, f"auto-import missing additionalTextEdits: {ai}")
            ai_applied = _sota_apply_text_edits(auto_txt, ai["additionalTextEdits"])
            _assert(
                any("auto_src" in ln and "import" in ln and "UniqueAutoImportHelper" in ln for ln in ai_applied.splitlines()),
                f"auto-import edit missing import line: {ai_applied!r}",
            )

            am_uri = (ws / "auto_merge.mojo").as_uri()
            am_items = _sota_completion_items(
                client.request("textDocument/completion", {"textDocument": {"uri": am_uri}, "position": _sota_pos_after_u16(auto_merge_txt, "_ = Uni")})
            )
            am_ai = _sota_first_or_fail(
                am_items,
                lambda it: it.get("label") == "UniqueAutoImportHelper",
                f"auto-import merge test missing UniqueAutoImportHelper: {[i.get('label') for i in am_items[:20]]}",
            )
            am_applied = _sota_apply_text_edits(auto_merge_txt, am_ai.get("additionalTextEdits") or [])
            _assert(
                any("from auto_src import" in ln and "auto_existing" in ln and "UniqueAutoImportHelper" in ln for ln in am_applied.splitlines()),
                f"auto-import must merge cleanly into existing 'from auto_src import auto_existing':\n{am_applied}",
            )

            # 5. Fuzzy / subsequence ranking (prefix > word-boundary/snake_case > plain subsequence)
            fz_uri = (ws / "fuzzy.mojo").as_uri()
            fz_items = _sota_completion_items(
                client.request("textDocument/completion", {"textDocument": {"uri": fz_uri}, "position": _sota_pos_after_u16(fuzzy_txt, "_ = rctx")})
            )
            fz_labels = [str(it.get("label") or "") for it in fz_items]
            for expected_lbl in ("rctx", "run_check_text", "ResolverContext", "xarbcytzxm"):
                _assert(expected_lbl in fz_labels, f"fuzzy completion missing {expected_lbl!r}: {fz_labels[:25]}")
            _assert(
                fz_labels.index("rctx") < fz_labels.index("run_check_text") < fz_labels.index("xarbcytzxm"),
                f"expected exact 'rctx' < snake_case boundary 'run_check_text' < subsequence 'xarbcytzxm': {fz_labels[:20]}",
            )
            _assert(
                fz_labels.index("rctx") < fz_labels.index("ResolverContext"),
                f"exact prefix 'rctx' must outrank 'ResolverContext': {fz_labels[:15]}",
            )

            # 6. Deprecated completion item tag + resolve replacement text
            dep_uri = (ws / "dep.mojo").as_uri()
            dep_items = _sota_completion_items(
                client.request("textDocument/completion", {"textDocument": {"uri": dep_uri}, "position": _sota_pos_after_u16(dep_txt, "_ = legacy_h")})
            )
            dep_it = _sota_first_or_fail(
                dep_items,
                lambda it: it.get("label") == "legacy_helper",
                f"missing legacy_helper completion: {dep_items[:10]}",
            )
            _assert(
                1 in (dep_it.get("tags") or []) or dep_it.get("deprecated") is True,
                f"deprecated completion item must set tags:[1] or deprecated:true: {dep_it}",
            )
            dep_res = client.request("completionItem/resolve", dep_it).get("result") or {}
            dep_doc = str(((dep_res.get("documentation") or {}).get("value")) if isinstance(dep_res.get("documentation"), dict) else (dep_res.get("documentation") or ""))
            _assert(
                "modern_helper" in dep_doc and "use" in dep_doc.lower(),
                f"completionItem/resolve missing replacement text '(use modern_helper)': {dep_res}",
            )
        finally:
            _assert(client.shutdown() == 0, "ws D completion session exit != 0")

        # Separate session with snippetSupport=False
        plain_caps = _sota_modern_client_caps()
        plain_caps["textDocument"]["completion"]["completionItem"]["snippetSupport"] = False
        client_ns = _SotaLspClient("mo-lsp", [str(DEFAULT_V4_BIN), "--disable-prebuilt-packages", "-I", str(ws)], os.environ.copy(), ws)
        try:
            client_ns.initialize_custom(_sota_modern_init_params(workspace_folders=[{"uri": ws.as_uri(), "name": "ns"}], caps=plain_caps))
            _sota_open_doc(client_ns, (ws / "snip.mojo").as_uri(), snip_txt)
            _sota_open_doc(client_ns, (ws / "kw.mojo").as_uri(), "def")
            _sota_sync(client_ns)
            ns_items = _sota_completion_items(
                client_ns.request("textDocument/completion", {"textDocument": {"uri": (ws / "snip.mojo").as_uri()}, "position": _sota_pos_after_u16(snip_txt, "_ = take_pa")})
            )
            _assert(all(it.get("insertTextFormat") != 2 for it in ns_items), f"snippetSupport=False leaked snippet item: {ns_items[:10]}")
            ns_kw = _sota_completion_items(
                client_ns.request("textDocument/completion", {"textDocument": {"uri": (ws / "kw.mojo").as_uri()}, "position": {"line": 0, "character": 3}})
            )
            _assert(all(it.get("insertTextFormat") != 2 for it in ns_kw), f"snippetSupport=False leaked keyword snippet: {ns_kw[:10]}")
        finally:
            _assert(client_ns.shutdown() == 0, "snippetSupport=False session exit != 0")

    print("[PASS] test_sota_completions_ws_d")


def test_sota_code_actions_inlay_diag_hover_sig_ws_d() -> None:
    with tempfile.TemporaryDirectory(prefix="mo_lsp_d2_") as td:
        td_path = Path(td)
        ws = td_path / "ws"
        cache_dir = _sota_shared_cache_dir()
        ws.mkdir()
        (ws / "third_party" / "tp_pkg").mkdir(parents=True)
        (ws / "third_party" / "tp_pkg" / "__init__.mojo").write_text("struct TpThing:\n    var x: Int\n", encoding="utf-8")
        (ws / "local_a.mojo").write_text("struct A:\n    var v: Int\n", encoding="utf-8")
        (ws / "local_b.mojo").write_text("struct B:\n    var v: Int\n", encoding="utf-8")
        (ws / "unused_mod.mojo").write_text("struct NeverUsed:\n    var v: Int\n", encoding="utf-8")
        (ws / "wildcard_mod.mojo").write_text("def wc_fn() -> Int:\n    return 0\n", encoding="utf-8")
        (ws / "magic_lib.mojo").write_text("def MagicExportedSym() -> Int:\n    return 42\n", encoding="utf-8")
        (ws / "pkg_re").mkdir()
        (ws / "pkg_re" / "inner.mojo").write_text("struct ReExported:\n    var v: Int\n", encoding="utf-8")
        pkg_init_p = ws / "pkg_re" / "__init__.mojo"
        pkg_init_txt = "from .inner import ReExported\n"
        pkg_init_p.write_text(pkg_init_txt, encoding="utf-8")

        org_txt = (
            "from local_b import B\n"
            "from std.collections import Dict\n"
            "from local_a import A\n"
            "from tp_pkg import TpThing\n"
            "from local_a import A\n"
            "from unused_mod import NeverUsed\n"
            "from wildcard_mod import *\n"
            "from std.collections import List\n"
            "def use_imports(a: A, b: B, t: TpThing):\n"
            "    var l = List[Int]()\n"
            "    var d = Dict[String, Int]()\n"
            "    _ = l\n"
            "    _ = d\n"
        )
        auto_ca_txt = "def need_sym() -> Int:\n    return MagicExportedSym()\n"
        trait_ca_txt = (
            "trait Greeter:\n"
            "    def greet(self, name: String) -> String: ...\n"
            "struct Bot(Greeter):\n"
            "    var id: Int\n"
        )
        rw_txt = (
            "def rw_fn(a: Int, b: Int) -> Int:\n"
            "    var count = 42\n"
            "    return count + a + b * 2\n"
        )
        fixall_txt = (
            "fn old_mig(borrowed x: Int) -> Int:\n"
            "    return x\n"
        )
        inlay_txt = (
            "struct Inner(Copyable, Movable):\n"
            "    var v: Int\n"
            "    def val(self) -> Int:\n"
            "        return self.v\n"
            "struct Outer:\n"
            "    var inner: Inner\n"
            "    def get_inner(self) -> Inner:\n"
            "        return self.inner.copy()\n"
            "def make_pair(alpha_num: Int, beta_num: Int) -> Int:\n"
            "    return alpha_num + beta_num\n"
            "def bump(mut target: Int):\n"
            "    target += 1\n"
            "def ih_caller(o: Outer) -> Int:\n"
            "    var p = make_pair(\n"
            "        10,\n"
            "        20,\n"
            "    )\n"
            "    bump(p)\n"
            "    var chained = o.get_inner().val()\n"
            "    return p + chained\n"
        )
        diag_hover_txt = (
            "from std.collections import Dict\n"
            "trait Shape:\n"
            "    def area(self) -> Int: ...\n"
            "struct Circle(Shape):\n"
            "    \"\"\"Circle geometry docs.\"\"\"\n"
            "    var radius: Int\n"
            "    def area(self) -> Int:\n"
            "        return self.radius * self.radius\n"
            "@deprecated(\"old msg\", use=new_fn)\n"
            "def old_fn() -> Int:\n"
            "    \"\"\"Legacy helper doc.\"\"\"\n"
            "    return 1\n"
            "@deprecated(use=new_fn)\n"
            "def old_fn_diag() -> Int:\n"
            "    return 1\n"
            "@stable(since=\"2.1\")\n"
            "def new_fn() -> Int:\n"
            "    return 2\n"
            "def use_old() -> Int:\n"
            "    var never_read = 123\n"
            "    return old_fn() + old_fn_diag()\n"
        )
        sig_uni_txt = (
            "def greet_uni(prefix: String = \"🚀café\", target: String = \"world\") -> String:\n"
            "    return prefix + target\n"
            "def call_uni():\n"
            "    _ = greet_uni(\"hi\", \"x\")\n"
        )

        docs = {
            "org.mojo": org_txt,
            "pkg_re/__init__.mojo": pkg_init_txt,
            "auto_ca.mojo": auto_ca_txt,
            "trait_ca.mojo": trait_ca_txt,
            "rw.mojo": rw_txt,
            "fixall.mojo": fixall_txt,
            "inlay.mojo": inlay_txt,
            "diag_hover.mojo": diag_hover_txt,
            "sig_uni.mojo": sig_uni_txt,
        }
        for rel, txt in docs.items():
            (ws / rel).write_text(txt, encoding="utf-8")

        client = _SotaLspClient(
            "mo-lsp",
            [str(DEFAULT_V4_BIN), "--cache-dir", str(cache_dir)],
            os.environ.copy(),
            ws,
        )
        try:
            client.initialize_custom(
                _sota_modern_init_params(
                    workspace_folders=[{"uri": ws.as_uri(), "name": "d2"}],
                    init_options={
                        "diagnostics": {"unusedWarnings": True},
                        "inlayHints": {"ownershipHints": True},
                    },
                ),
                timeout=60.0,
            )
            for rel, txt in docs.items():
                _sota_open_doc(client, (ws / rel).as_uri(), txt)
            _sota_sync(client)

            # 1a. source.organizeImports (3-way grouping + alphabetical + dedup + unused drop + `only` filter)
            org_uri = (ws / "org.mojo").as_uri()
            org_ca = client.request(
                "textDocument/codeAction",
                {
                    "textDocument": {"uri": org_uri},
                    "range": {"start": {"line": 0, "character": 0}, "end": {"line": 7, "character": 32}},
                    "context": {"diagnostics": [], "only": ["source.organizeImports"]},
                },
            ).get("result") or []
            _assert(
                all(str(a.get("kind") or "").startswith("source.organizeImports") for a in org_ca),
                f"codeAction 'only' filter leaked non-organizeImports kinds: {org_ca}",
            )
            org_act = _sota_first_or_fail(
                org_ca,
                lambda a: str(a.get("kind") or "").startswith("source.organizeImports"),
                f"missing source.organizeImports action: {org_ca}",
            )
            org_eds = [e for u, e in _sota_workspace_edit_all_edits(org_act.get("edit")) if u == org_uri]
            org_after = _sota_apply_text_edits(org_txt, org_eds)
            _assert("NeverUsed" not in org_after, f"organizeImports must drop unused import:\n{org_after}")
            _assert("wildcard_mod import *" in org_after, f"organizeImports must preserve wildcard import:\n{org_after}")
            _assert(org_after.count("from local_a import A") == 1, f"organizeImports must deduplicate imports:\n{org_after}")
            for req_tok in ("std.collections", "List", "Dict", "from tp_pkg import TpThing", "from local_a import A", "from local_b import B"):
                _assert(req_tok in org_after, f"organizeImports dropped required import {req_tok!r}:\n{org_after}")
            _assert(
                org_after.find("std.collections")
                < org_after.find("from tp_pkg")
                < org_after.find("from local_a")
                < org_after.find("from local_b"),
                f"organizeImports must group std < third_party < local alphabetically:\n{org_after}",
            )

            # __init__.mojo re-exports preserved
            pi_uri = pkg_init_p.as_uri()
            pi_ca = client.request(
                "textDocument/codeAction",
                {
                    "textDocument": {"uri": pi_uri},
                    "range": {"start": {"line": 0, "character": 0}, "end": {"line": 1, "character": 0}},
                    "context": {"diagnostics": [], "only": ["source.organizeImports"]},
                },
            ).get("result") or []
            for a in pi_ca:
                if str(a.get("kind") or "").startswith("source.organizeImports") and a.get("edit"):
                    pi_after = _sota_apply_text_edits(pkg_init_txt, [e for u, e in _sota_workspace_edit_all_edits(a["edit"]) if u == pi_uri])
                    _assert("ReExported" in pi_after, f"organizeImports must preserve __init__.mojo re-export:\n{pi_after}")

            # 1b. Quickfix auto-import on undefined symbol (`only` filter enforced + symbol in import line)
            aca_uri = (ws / "auto_ca.mojo").as_uri()
            aca_diags = _sota_push_diags_for_uri(client, aca_uri)
            aca_ca = client.request(
                "textDocument/codeAction",
                {
                    "textDocument": {"uri": aca_uri},
                    "range": {"start": {"line": 1, "character": 0}, "end": {"line": 1, "character": 30}},
                    "context": {"diagnostics": aca_diags, "only": ["quickfix"]},
                },
            ).get("result") or []
            _assert(
                all(str(a.get("kind") or "").startswith("quickfix") for a in aca_ca),
                f"codeAction 'only'=['quickfix'] leaked other kinds: {aca_ca}",
            )
            ai_act = _sota_first_or_fail(
                aca_ca,
                lambda a: "Import" in str(a.get("title") or "") and "MagicExportedSym" in str(a.get("title") or "") and "magic_lib" in str(a.get("title") or ""),
                f"missing auto-import quickfix: {aca_ca}",
            )
            aca_after = _sota_apply_text_edits(auto_ca_txt, [e for u, e in _sota_workspace_edit_all_edits(ai_act.get("edit")) if u == aca_uri])
            _assert(
                any("magic_lib" in ln and "import" in ln and "MagicExportedSym" in ln for ln in aca_after.splitlines()),
                f"auto-import quickfix must add MagicExportedSym import line:\n{aca_after}",
            )

            # 1c. Implement missing trait methods inside struct Bot body
            tca_uri = (ws / "trait_ca.mojo").as_uri()
            tca_pos = _find_pos(trait_ca_txt, "struct Bot(Greeter):")
            tca_ca = client.request(
                "textDocument/codeAction",
                {
                    "textDocument": {"uri": tca_uri},
                    "range": {"start": tca_pos, "end": {"line": tca_pos["line"], "character": 19}},
                    "context": {"diagnostics": []},
                },
            ).get("result") or []
            impl_act = _sota_first_or_fail(
                tca_ca,
                lambda a: "trait" in str(a.get("title") or "").lower() or "implement" in str(a.get("title") or "").lower() or "greet" in str(a.get("title") or "").lower(),
                f"missing implement-trait-methods action: {tca_ca}",
            )
            tca_after = _sota_apply_text_edits(trait_ca_txt, [e for u, e in _sota_workspace_edit_all_edits(impl_act.get("edit")) if u == tca_uri])
            bot_idx = tca_after.find("struct Bot(Greeter):")
            bot_tail = tca_after[bot_idx:] if bot_idx >= 0 else ""
            greet_lines = [ln for ln in bot_tail.splitlines() if "def greet(" in ln]
            _assert(
                len(greet_lines) >= 1 and "String" in greet_lines[0],
                f"missing greet stub with String signature inside struct Bot:\n{tca_after}",
            )

            # 1d. Add explicit type annotation (refactor.rewrite)
            rw_uri = (ws / "rw.mojo").as_uri()
            cnt_pos = _find_pos(rw_txt, "var count = 42")
            rw_ca = client.request(
                "textDocument/codeAction",
                {
                    "textDocument": {"uri": rw_uri},
                    "range": {"start": cnt_pos, "end": {"line": cnt_pos["line"], "character": len("    var count = 42")}},
                    "context": {"diagnostics": [], "only": ["refactor.rewrite"]},
                },
            ).get("result") or []
            _assert(
                all(str(a.get("kind") or "").startswith("refactor.rewrite") for a in rw_ca),
                f"codeAction 'only'=['refactor.rewrite'] leaked other kinds: {rw_ca}",
            )
            ann_act = _sota_first_or_fail(
                rw_ca,
                lambda a: str(a.get("kind") or "").startswith("refactor.rewrite"),
                f"missing refactor.rewrite type annotation action: {rw_ca}",
            )
            rw_after = _sota_apply_text_edits(rw_txt, [e for u, e in _sota_workspace_edit_all_edits(ann_act.get("edit")) if u == rw_uri])
            _assert("var count: Int = 42" in rw_after, f"type annotation edit must produce 'var count: Int = 42':\n{rw_after}")

            # 1e. Extract variable (refactor.extract)
            ext_st = _find_pos(rw_txt, "b * 2")
            ext_en = _sota_pos_after_u16(rw_txt, "b * 2")
            ext_ca = client.request(
                "textDocument/codeAction",
                {
                    "textDocument": {"uri": rw_uri},
                    "range": {"start": ext_st, "end": ext_en},
                    "context": {"diagnostics": [], "only": ["refactor.extract"]},
                },
            ).get("result") or []
            _assert(
                all(str(a.get("kind") or "").startswith("refactor.extract") for a in ext_ca),
                f"codeAction 'only'=['refactor.extract'] leaked other kinds: {ext_ca}",
            )
            ext_act = _sota_first_or_fail(
                ext_ca,
                lambda a: str(a.get("kind") or "").startswith("refactor.extract"),
                f"missing refactor.extract action: {ext_ca}",
            )
            ext_after = _sota_apply_text_edits(rw_txt, [e for u, e in _sota_workspace_edit_all_edits(ext_act.get("edit")) if u == rw_uri])
            ext_lines = ext_after.splitlines()
            _assert(
                ext_after != rw_txt
                and ext_after.count("var ") >= 2
                and any("var " in ln and "b * 2" in ln for ln in ext_lines)
                and not any(ln.lstrip().startswith("return ") and "b * 2" in ln for ln in ext_lines),
                f"extract variable must move 'b * 2' out of return into a new var line:\n{ext_after}",
            )

            # 1f. source.fixAll
            fa_uri = (ws / "fixall.mojo").as_uri()
            fa_ca = client.request(
                "textDocument/codeAction",
                {
                    "textDocument": {"uri": fa_uri},
                    "range": {"start": {"line": 0, "character": 0}, "end": {"line": 2, "character": 0}},
                    "context": {"diagnostics": [], "only": ["source.fixAll"]},
                },
            ).get("result") or []
            _assert(
                all(str(a.get("kind") or "").startswith("source.fixAll") for a in fa_ca),
                f"codeAction 'only'=['source.fixAll'] leaked other kinds: {fa_ca}",
            )
            fa_act = _sota_first_or_fail(
                fa_ca,
                lambda a: str(a.get("kind") or "").startswith("source.fixAll"),
                f"missing source.fixAll action: {fa_ca}",
            )
            fa_eds = [e for u, e in _sota_workspace_edit_all_edits(fa_act.get("edit")) if u == fa_uri]
            _assert(len(fa_eds) >= 1, f"source.fixAll returned empty edits: {fa_act}")
            fa_after = _sota_apply_text_edits(fixall_txt, fa_eds)
            _assert(
                fa_after != fixall_txt and "def old_mig(" in fa_after and "read x: Int" in fa_after,
                f"source.fixAll did not apply fn->def and borrowed->read:\n{fa_after}",
            )

            # 2. Inlay Hints (labelParts, exact lines for multi-line params, chained return, ownership toggle, resolve)
            ih_uri = (ws / "inlay.mojo").as_uri()
            hints = client.request(
                "textDocument/inlayHint",
                {"textDocument": {"uri": ih_uri}, "range": {"start": {"line": 0, "character": 0}, "end": {"line": len(inlay_txt.splitlines()), "character": 0}}},
            ).get("result") or []
            _assert(isinstance(hints, list) and len(hints) >= 2, f"expected rich inlayHints: {hints}")
            _assert(
                all(isinstance(h.get("label"), list) and all(isinstance(p, dict) and isinstance(p.get("value"), str) for p in h["label"]) for h in hints),
                f"expected InlayHintLabelPart[] on modern client: {hints}",
            )
            alpha_ln = _find_pos(inlay_txt, "10,")["line"]
            beta_ln = _find_pos(inlay_txt, "20,")["line"]
            bump_ln = _find_pos(inlay_txt, "bump(p)")["line"]
            chained_ln = _find_pos(inlay_txt, "var chained =")["line"]

            _assert(
                any(h["position"]["line"] == alpha_ln and "alpha_num" in _sota_hint_label_text(h) for h in hints),
                f"missing alpha_num hint on line {alpha_ln}: {hints}",
            )
            _assert(
                any(h["position"]["line"] == beta_ln and "beta_num" in _sota_hint_label_text(h) for h in hints),
                f"missing beta_num hint on line {beta_ln}: {hints}",
            )
            _assert(
                any(h["position"]["line"] == chained_ln and "Int" in _sota_hint_label_text(h) for h in hints),
                f"missing chained return type hint 'Int' on line {chained_ln}: {hints}",
            )
            _assert(
                any(h["position"]["line"] == bump_ln and "mut" in _sota_hint_label_text(h) for h in hints),
                f"missing ownership/mutating arg hint 'mut' on line {bump_ln}: {hints}",
            )

            res_target = next((h for h in hints if h.get("data") is not None), hints[0])
            res_hint = client.request("inlayHint/resolve", res_target).get("result") or {}
            has_loc = isinstance(res_hint.get("label"), list) and any(isinstance(p, dict) and p.get("location") for p in res_hint["label"])
            has_tip = bool(res_hint.get("tooltip")) or (
                isinstance(res_hint.get("label"), list) and any(isinstance(p, dict) and p.get("tooltip") for p in res_hint["label"])
            )
            _assert(has_loc or has_tip, f"inlayHint/resolve must populate location or tooltip: {res_hint}")

            client.notify("workspace/didChangeConfiguration", {"settings": {"inlayHints": {"ownershipHints": False}}})
            _sota_sync(client)
            hints_no_own = client.request(
                "textDocument/inlayHint",
                {"textDocument": {"uri": ih_uri}, "range": {"start": {"line": 0, "character": 0}, "end": {"line": len(inlay_txt.splitlines()), "character": 0}}},
            ).get("result") or []
            _assert(
                len(hints_no_own) >= 1 and all("mut" not in _sota_hint_label_text(h) for h in hints_no_own),
                f"ownershipHints=False toggle failed (must keep non-ownership hints and drop 'mut'): {[_sota_hint_label_text(h) for h in hints_no_own]}",
            )

            # 3. Diagnostics tags (deprecated=2, unnecessary=1) + non-empty "code" + unusedWarnings toggle
            dh_uri = (ws / "diag_hover.mojo").as_uri()
            dh_diags = _sota_push_diags_for_uri(client, dh_uri)
            _assert(
                any(
                    isinstance(d.get("code"), (str, int))
                    and not isinstance(d.get("code"), bool)
                    and bool(str(d.get("code")).strip())
                    for d in dh_diags
                ),
                f"modern pushDiagnostics missing non-empty 'code': {dh_diags}",
            )
            _assert(any(2 in (d.get("tags") or []) for d in dh_diags), f"expected deprecated tag=2 in diagnostics: {dh_diags}")
            _assert(any(1 in (d.get("tags") or []) for d in dh_diags), f"expected unnecessary tag=1 in diagnostics: {dh_diags}")

            client.notify("workspace/didChangeConfiguration", {"settings": {"diagnostics": {"unusedWarnings": False}}})
            _sota_sync(client)
            after_cfg_idx = len(client.diag_events)
            _sota_change_doc_full(client, dh_uri, diag_hover_txt + "\n", version=2)
            _sota_sync(client)
            dh_no_unused = _sota_push_diags_for_uri(client, dh_uri, after_index=after_cfg_idx)
            _assert(
                all(1 not in (d.get("tags") or []) for d in dh_no_unused),
                f"diagnostics.unusedWarnings=False must suppress tag=1 diagnostics: {dh_no_unused}",
            )
            _assert(
                any(2 in (d.get("tags") or []) for d in dh_no_unused),
                f"diagnostics.unusedWarnings=False must preserve deprecated tag=2: {dh_no_unused}",
            )

            # 4. Hover CST @deprecated("old msg", use=new_fn) at call site + @stable(since="2.1") + breadcrumb + Markdown
            use_old_ln = _find_pos(diag_hover_txt, "def use_old()")["line"]
            old_call = _find_pos(diag_hover_txt, "old_fn()", start_line=use_old_ln)
            h_old = _hover_text(client.request("textDocument/hover", {"textDocument": {"uri": dh_uri}, "position": old_call}))
            _assert("old msg" in h_old and "new_fn" in h_old and "(use " in h_old, f"CST @deprecated hover missing '(use new_fn)': {h_old!r}")
            _assert("Legacy helper doc." in h_old, f"hover missing docstring: {h_old!r}")
            _assert("diag_hover" in h_old, f"hover missing module breadcrumb 'diag_hover': {h_old!r}")

            new_fn_pos = _find_pos(diag_hover_txt, "def new_fn()")
            h_new = _hover_text(client.request("textDocument/hover", {"textDocument": {"uri": dh_uri}, "position": {"line": new_fn_pos["line"], "character": 4}}))
            _assert("since" in h_new.lower() and "2.1" in h_new, f"hover missing @stable(since=\"2.1\") badge: {h_new!r}")

            circ_pos = _find_pos(diag_hover_txt, "Circle(Shape)")
            h_circ = _hover_text(client.request("textDocument/hover", {"textDocument": {"uri": dh_uri}, "position": circ_pos}))
            _assert(
                "Circle geometry docs." in h_circ and "Shape" in h_circ and "radius" in h_circ,
                f"struct hover missing docstring/conformance/field summary: {h_circ!r}",
            )

            # 5. Signature Help UTF-16 labelOffsetSupport with surrogate-pair emoji before param + activeParameter == 1
            su_uri = (ws / "sig_uni.mojo").as_uri()
            sh_pos = _sota_pos_after_u16(sig_uni_txt, 'greet_uni("hi", ')
            sh_res = (client.request("textDocument/signatureHelp", {"textDocument": {"uri": su_uri}, "position": sh_pos}).get("result")) or {}
            sigs = sh_res.get("signatures") or []
            _assert(len(sigs) >= 1, f"expected signatureHelp result: {sh_res}")
            _assert(sh_res.get("activeParameter") == 1, f"expected activeParameter == 1, got {sh_res}")
            act_sig = sigs[sh_res.get("activeSignature", 0)]
            sig_label = str(act_sig.get("label") or "")
            _assert("🚀café" in sig_label, f"expected Unicode default in sig label: {sig_label!r}")
            params = act_sig.get("parameters") or []
            _assert(len(params) >= 2, f"expected 2 parameters: {act_sig}")
            p1_lbl = params[1].get("label")
            _assert(
                isinstance(p1_lbl, list) and len(p1_lbl) == 2 and all(isinstance(v, int) for v in p1_lbl),
                f"expected UTF-16 [start, end] parameter label offsets: {params[1]}",
            )
            sliced = _sota_utf16_slice(sig_label, p1_lbl[0], p1_lbl[1])
            _assert("target" in sliced and "String" in sliced and "world" in sliced, f"UTF-16 slice mismatch: {sliced!r} from {sig_label!r} [{p1_lbl}]")
            char_idx = sig_label.find(sliced)
            _assert(char_idx >= 0 and len(sig_label[:char_idx].encode("utf-8")) != p1_lbl[0], "test precondition failed: emoji must differentiate UTF-8 bytes from UTF-16 code units")
        finally:
            _assert(client.shutdown() == 0, "ws D2 session exit != 0")

        # Negative capability gating: labelOffsetSupport=False must emit string parameter labels, not [start, end]
        no_off_caps = _sota_modern_client_caps()
        no_off_caps["textDocument"]["signatureHelp"]["signatureInformation"]["parameterInformation"]["labelOffsetSupport"] = False
        cl_no_off = _SotaLspClient("mo-lsp", [str(DEFAULT_V4_BIN), "--disable-prebuilt-packages"], os.environ.copy(), ws)
        try:
            cl_no_off.initialize_custom(_sota_modern_init_params(workspace_folders=[{"uri": ws.as_uri(), "name": "no_off"}], caps=no_off_caps))
            su_uri = (ws / "sig_uni.mojo").as_uri()
            _sota_open_doc(cl_no_off, su_uri, sig_uni_txt)
            _sota_sync(cl_no_off)
            sh_pos = _sota_pos_after_u16(sig_uni_txt, 'greet_uni("hi", ')
            sh_str_res = (cl_no_off.request("textDocument/signatureHelp", {"textDocument": {"uri": su_uri}, "position": sh_pos}).get("result")) or {}
            str_sigs = sh_str_res.get("signatures") or []
            _assert(len(str_sigs) >= 1, f"expected signatureHelp with labelOffsetSupport=False: {sh_str_res}")
            str_params = str_sigs[0].get("parameters") or []
            _assert(
                len(str_params) >= 2 and all(isinstance(p.get("label"), str) for p in str_params),
                f"labelOffsetSupport=False must emit string labels, not offsets: {str_params}",
            )
        finally:
            _assert(cl_no_off.shutdown() == 0, "labelOffsetSupport=False session exit != 0")

    print("[PASS] test_sota_code_actions_inlay_diag_hover_sig_ws_d")


def test_sota_boundaries_and_notebooks() -> None:
    # 1. Invalid / negative / out-of-range / EOF positions + read-only mojoc:// safety
    with tempfile.TemporaryDirectory(prefix="mo_lsp_bnd_") as td:
        td_path = Path(td)
        ws = td_path / "ws"
        cache_dir = _sota_shared_cache_dir()
        ws.mkdir()
        has_std = _sota_has_repo_std_mojoc()
        small_txt = "def small(x: Int) -> Int:\n    return x\n"
        small_p = ws / "small.mojo"
        small_p.write_text(small_txt, encoding="utf-8")
        small_uri = small_p.as_uri()
        client = _SotaLspClient(
            "mo-lsp",
            [str(DEFAULT_V4_BIN), "--cache-dir", str(cache_dir)],
            os.environ.copy(),
            ws,
        )
        try:
            client.initialize_custom(
                _sota_modern_init_params(workspace_folders=[{"uri": ws.as_uri(), "name": "bnd"}]),
                timeout=60.0,
            )
            _sota_open_doc(client, small_uri, small_txt)
            _sota_sync(client)

            fmt_opts = {"tabSize": 4, "insertSpaces": True}
            for bad_pos in (
                {"line": -1, "character": -1},
                {"line": 9999, "character": 9999},
                {"line": 2, "character": 0},
                {"line": 0, "character": 500},
            ):
                for method, extra in (
                    ("textDocument/prepareCallHierarchy", {}),
                    ("textDocument/prepareTypeHierarchy", {}),
                    ("textDocument/linkedEditingRange", {}),
                    ("textDocument/completion", {}),
                    ("textDocument/signatureHelp", {}),
                    ("textDocument/hover", {}),
                    ("textDocument/onTypeFormatting", {"ch": "\n", "options": fmt_opts}),
                ):
                    r = client.request(method, {"textDocument": {"uri": small_uri}, "position": bad_pos, **extra})
                    _assert("_error" not in r, f"{method} crashed on {bad_pos}: {r}")
                    if "error" in r:
                        _assert(
                            (r["error"] or {}).get("code") != -32603,
                            f"{method} returned internal error -32603 on {bad_pos}: {r}",
                        )
            for method, params in (
                ("textDocument/codeLens", {"textDocument": {"uri": small_uri}}),
                ("textDocument/documentLink", {"textDocument": {"uri": small_uri}}),
                ("textDocument/formatting", {"textDocument": {"uri": small_uri}, "options": fmt_opts}),
                ("textDocument/rangeFormatting", {"textDocument": {"uri": small_uri}, "range": {"start": {"line": 99, "character": 0}, "end": {"line": 120, "character": 0}}, "options": fmt_opts}),
                ("textDocument/inlayHint", {"textDocument": {"uri": small_uri}, "range": {"start": {"line": 99, "character": 0}, "end": {"line": 120, "character": 0}}}),
                ("textDocument/codeAction", {"textDocument": {"uri": small_uri}, "range": {"start": {"line": 99, "character": 0}, "end": {"line": 120, "character": 0}}, "context": {"diagnostics": []}}),
            ):
                r = client.request(method, params)
                _assert("_error" not in r, f"{method} crashed on boundary params: {r}")
                if "error" in r:
                    _assert(
                        (r["error"] or {}).get("code") != -32603,
                        f"{method} returned internal error -32603 on boundary params: {r}",
                    )
            _sota_sync(client)

            if has_std:
                d_int = client.request("textDocument/definition", {"textDocument": {"uri": small_uri}, "position": _find_pos(small_txt, "Int")})
                mojoc_uris = [u for u, _ in _def_targets(d_int) if u.startswith("mojoc://")]
                _assert(len(mojoc_uris) >= 1, f"expected mojoc:// URI for Int definition: {d_int}")
                m_uri = mojoc_uris[0]
                for method, params in (
                    ("textDocument/formatting", {"textDocument": {"uri": m_uri}, "options": fmt_opts}),
                    ("textDocument/rangeFormatting", {"textDocument": {"uri": m_uri}, "range": {"start": {"line": 0, "character": 0}, "end": {"line": 1, "character": 0}}, "options": fmt_opts}),
                    ("textDocument/onTypeFormatting", {"textDocument": {"uri": m_uri}, "position": {"line": 0, "character": 0}, "ch": "\n", "options": fmt_opts}),
                    ("textDocument/codeAction", {"textDocument": {"uri": m_uri}, "range": {"start": {"line": 0, "character": 0}, "end": {"line": 1, "character": 0}}, "context": {"diagnostics": []}}),
                    ("textDocument/linkedEditingRange", {"textDocument": {"uri": m_uri}, "position": {"line": 0, "character": 0}}),
                    ("textDocument/prepareRename", {"textDocument": {"uri": m_uri}, "position": {"line": 0, "character": 0}}),
                ):
                    r = client.request(method, params)
                    _assert("_error" not in r and "error" not in r, f"read-only mojoc:// {method} failed: {r}")
                    _assert(r.get("result") in (None, []), f"read-only mojoc:// {method} must return None/[]: {r}")
                _sota_sync(client)
        finally:
            _assert(client.shutdown() == 0, "boundary/mojoc session exit != 0")

    # 2. $/cancelRequest on heavy queued/active request (requires -32800 RequestCancelled)
    heavy_target = REPO_ROOT / "src" / "mo_v4" / "sema_expr" / "check_body.mojo"
    heavy_txt = heavy_target.read_text(encoding="utf-8")
    client_c = _SotaLspClient(
        "mo-lsp",
        [str(DEFAULT_V4_BIN), "--disable-prebuilt-packages", "-I", str(REPO_ROOT / "src"), "-I", str(REPO_ROOT / "third_party" / "perno")],
        os.environ.copy(),
        REPO_ROOT,
    )
    try:
        client_c.initialize_custom(_sota_modern_init_params(workspace_folders=[{"uri": REPO_ROOT.as_uri(), "name": "cancel"}]))
        _sota_open_doc(client_c, heavy_target.as_uri(), heavy_txt)
        rid = client_c.send_request_async("textDocument/diagnostic", {"textDocument": {"uri": heavy_target.as_uri()}})
        client_c.notify("$/cancelRequest", {"id": rid})
        cresp = client_c.wait_response(rid, timeout=20.0)
        _assert("_error" not in cresp, f"$/cancelRequest caused transport failure: {cresp}")
        _assert(
            "error" in cresp and isinstance(cresp["error"], dict) and cresp["error"].get("code") == -32800,
            f"expected -32800 RequestCancelled for cancelled request, got {cresp}",
        )
        _sota_sync(client_c)
        hov_ok = client_c.request("textDocument/hover", {"textDocument": {"uri": heavy_target.as_uri()}, "position": {"line": 0, "character": 0}})
        _assert("_error" not in hov_ok and "error" not in hov_ok, f"server unhealthy after cancel: {hov_ok}")
    finally:
        _assert(client_c.shutdown() == 0, "cancel session exit != 0")

    # 3. Malformed mo-lsp.json / .mo-lsp.json / pixi.toml / pyproject.toml
    for fname, bad_content in (
        ("mo-lsp.json", "{invalid json!!!"),
        (".mo-lsp.json", '{"codeLens": [broken}'),
        ("pixi.toml", "[tool.mo-lsp]\nincludePaths = [unclosed\n"),
        ("pyproject.toml", "[tool.mo-lsp]\nbad = ==\n"),
    ):
        with tempfile.TemporaryDirectory(prefix="mo_lsp_badcfg_") as td:
            ws = Path(td)
            (ws / fname).write_text(bad_content, encoding="utf-8")
            ok_txt = "def still_alive(x: Int) -> Int:\n    return x\n"
            ok_p = ws / "ok.mojo"
            ok_p.write_text(ok_txt, encoding="utf-8")
            cl_m = _SotaLspClient("mo-lsp", [str(DEFAULT_V4_BIN), "--disable-prebuilt-packages"], os.environ.copy(), Path("/"))
            try:
                init_m = cl_m.initialize_custom(_sota_modern_init_params(workspace_folders=[{"uri": ws.as_uri(), "name": "bad"}]))
                _assert("error" not in init_m and "_error" not in init_m, f"malformed {fname} broke init: {init_m}")
                _sota_open_doc(cl_m, ok_p.as_uri(), ok_txt)
                _sota_sync(cl_m)
                h = cl_m.request("textDocument/hover", {"textDocument": {"uri": ok_p.as_uri()}, "position": _find_pos(ok_txt, "still_alive")})
                _assert("still_alive" in _hover_text(h), f"malformed {fname} broke hover: {h}")
                cp = cl_m.request("textDocument/completion", {"textDocument": {"uri": ok_p.as_uri()}, "position": _sota_pos_after_u16(ok_txt, "return ")})
                _assert("error" not in cp and "_error" not in cp, f"malformed {fname} broke completion: {cp}")
            finally:
                _assert(cl_m.shutdown() == 0, f"malformed {fname} session exit != 0")

    # 4. Notebook Cell 2 translation with NON-ZERO virtual Mojo line offset (18-line Mojo cell c0 BEFORE c2!)
    with tempfile.TemporaryDirectory(prefix="mo_lsp_nb_cd_") as td:
        nb_p = Path(td) / "ws_cd.ipynb"
        nb_uri = nb_p.as_uri()
        c0_uri = f"vscode-notebook-cell:{nb_p.as_posix()}#c0"
        c1_uri = f"vscode-notebook-cell:{nb_p.as_posix()}#c1"
        c2_uri = f"vscode-notebook-cell:{nb_p.as_posix()}#c2"
        # 18 Mojo lines (> 16 lines of c2) so any untranslated virtual offset lands outside c2's line range!
        c0_txt = "".join(f"def nb_pre_{i}() -> Int:\n    return {i}\n" for i in range(9))
        c2_txt = (
            "trait NbTrait:\n"
            "    def run_nb(self) -> Int: ...\n"
            "struct NbImpl(NbTrait):\n"
            "    var n: Int\n"
            "    def run_nb(self) -> Int:\n"
            "        var doubled = self.n * 2\n"
            "        return doubled\n"
            "def nb_caller(a: NbImpl) -> Int:\n"
            "    var typed_n = 42\n"
            "    var res = a.run_nb()\n"
            "    return res + typed_n\n"
            "# https://example.com/nb\n"
            "def nb_unfmt( x:Int )->Int:\n"
            "  return x\n"
        )
        max_ln = len(c2_txt.splitlines())
        client_nb = _SotaLspClient("mo-lsp", [str(DEFAULT_V4_BIN), "--disable-prebuilt-packages"], os.environ.copy(), Path(td))
        try:
            client_nb.initialize_custom(_sota_modern_init_params(workspace_folders=[{"uri": Path(td).as_uri(), "name": "nbcd"}]))
            client_nb.notify(
                "notebookDocument/didOpen",
                {
                    "notebookDocument": {
                        "uri": nb_uri,
                        "notebookType": "jupyter-notebook",
                        "version": 1,
                        "cells": [
                            {"kind": 2, "document": c0_uri},
                            {"kind": 1, "document": c1_uri},
                            {"kind": 2, "document": c2_uri},
                        ],
                    },
                    "cellTextDocuments": [
                        {"uri": c0_uri, "languageId": "mojo", "version": 1, "text": c0_txt},
                        {"uri": c1_uri, "languageId": "markdown", "version": 1, "text": "# Section\n\nNotes\n"},
                        {"uri": c2_uri, "languageId": "mojo", "version": 1, "text": c2_txt},
                    ],
                },
            )
            _sota_sync(client_nb)

            # Call Hierarchy: prepare, incomingCalls, outgoingCalls
            ch_pos = _find_pos(c2_txt, "run_nb(self)", start_line=4)
            ch_res = client_nb.request("textDocument/prepareCallHierarchy", {"textDocument": {"uri": c2_uri}, "position": ch_pos}).get("result") or []
            _assert(len(ch_res) >= 1 and ch_res[0]["uri"] == c2_uri and ch_res[0]["range"]["start"]["line"] == ch_pos["line"], f"nb prepareCallHierarchy offset wrong: {ch_res}")
            nb_inc = client_nb.request("callHierarchy/incomingCalls", {"item": ch_res[0]}).get("result") or []
            _assert(
                any((c.get("from") or {}).get("name") == "nb_caller" and (c.get("from") or {}).get("uri") == c2_uri and (c.get("from") or {}).get("range", {}).get("start", {}).get("line") == 7 for c in nb_inc),
                f"nb incomingCalls offset/uri wrong: {nb_inc}",
            )
            caller_ch = client_nb.request("textDocument/prepareCallHierarchy", {"textDocument": {"uri": c2_uri}, "position": _find_pos(c2_txt, "nb_caller(")}).get("result") or []
            _assert(len(caller_ch) >= 1 and caller_ch[0]["uri"] == c2_uri and caller_ch[0]["range"]["start"]["line"] == 7, f"nb prepareCallHierarchy(nb_caller) wrong: {caller_ch}")
            nb_out = client_nb.request("callHierarchy/outgoingCalls", {"item": caller_ch[0]}).get("result") or []
            _assert(
                any((c.get("to") or {}).get("name") == "run_nb" and (c.get("to") or {}).get("uri") == c2_uri and (c.get("to") or {}).get("range", {}).get("start", {}).get("line") == ch_pos["line"] for c in nb_out),
                f"nb outgoingCalls offset/uri wrong: {nb_out}",
            )

            # Type Hierarchy: prepare, supertypes, subtypes
            th_pos = _find_pos(c2_txt, "NbImpl(NbTrait)")
            th_res = client_nb.request("textDocument/prepareTypeHierarchy", {"textDocument": {"uri": c2_uri}, "position": th_pos}).get("result") or []
            _assert(len(th_res) >= 1 and th_res[0]["uri"] == c2_uri and th_res[0]["range"]["start"]["line"] == th_pos["line"], f"nb prepareTypeHierarchy offset wrong: {th_res}")
            nb_sup = client_nb.request("typeHierarchy/supertypes", {"item": th_res[0]}).get("result") or []
            trait_item = _sota_first_or_fail(
                nb_sup,
                lambda it: it.get("name") == "NbTrait" and it.get("uri") == c2_uri and it.get("range", {}).get("start", {}).get("line") == 0,
                f"nb supertypes offset/uri wrong: {nb_sup}",
            )
            nb_sub = client_nb.request("typeHierarchy/subtypes", {"item": trait_item}).get("result") or []
            _assert(
                any(it.get("name") == "NbImpl" and it.get("uri") == c2_uri and it.get("range", {}).get("start", {}).get("line") == th_pos["line"] for it in nb_sub),
                f"nb subtypes offset/uri wrong: {nb_sub}",
            )

            # Code Lens + resolve (exact declaration lines)
            cl_res = client_nb.request("textDocument/codeLens", {"textDocument": {"uri": c2_uri}}).get("result") or []
            cl_lines = {l["range"]["start"]["line"] for l in cl_res}
            expected_cl_lines = {0, 1, 2, 4, 7, 12}
            _assert(
                len(cl_res) >= 3 and cl_lines.issubset(expected_cl_lines) and {0, 2, 7}.issubset(cl_lines),
                f"nb codeLens lines mismatch: got={sorted(cl_lines)} expected_subset={sorted(expected_cl_lines)} raw={cl_res}",
            )
            cl_target = next((l for l in cl_res if not l.get("command")), cl_res[0])
            cl_resolved = client_nb.request("codeLens/resolve", cl_target)
            _assert("error" not in cl_resolved and "_error" not in cl_resolved and isinstance(cl_resolved.get("result"), dict), f"nb codeLens/resolve failed: {cl_resolved}")
            cl_cmd = cl_resolved["result"].get("command") or {}
            _assert(isinstance(cl_cmd.get("title"), str) and len(cl_cmd["title"]) > 0, f"nb codeLens/resolve missing command.title: {cl_resolved}")
            _assert(not _sota_contains_uri_prefix(cl_resolved["result"], "mo-notebook://"), f"nb codeLens/resolve leaked mo-notebook://: {cl_resolved}")

            # Document Link (exact line 11)
            url_ln = _find_pos(c2_txt, "https://example.com/nb")["line"]
            dl_res = client_nb.request("textDocument/documentLink", {"textDocument": {"uri": c2_uri}}).get("result") or []
            _assert(any(lk.get("target") == "https://example.com/nb" and lk["range"]["start"]["line"] == url_ln for lk in dl_res), f"nb documentLink offset wrong: {dl_res}")

            # Full formatting (applied text actually formats line 13)
            fmt_eds = client_nb.request("textDocument/formatting", {"textDocument": {"uri": c2_uri}, "options": {"tabSize": 4, "insertSpaces": True}}, timeout=20.0).get("result") or []
            _assert(len(fmt_eds) >= 1 and all(0 <= e["range"]["start"]["line"] <= max_ln and 0 <= e["range"]["end"]["line"] <= max_ln for e in fmt_eds), f"nb formatting offset wrong: {fmt_eds}")
            nb_formatted = _sota_apply_text_edits(c2_txt, fmt_eds)
            nb_lines = nb_formatted.splitlines()
            unfmt_idx = _sota_first_or_fail(
                [{"i": i, "line": ln} for i, ln in enumerate(nb_lines)],
                lambda d: d["line"].startswith("def nb_unfmt"),
                f"nb formatting lost 'def nb_unfmt':\n{nb_formatted}",
            )["i"]
            _assert(
                unfmt_idx + 1 < len(nb_lines) and nb_lines[unfmt_idx + 1] == "    return x",
                f"nb formatting did not fix body after def nb_unfmt:\n{nb_formatted}",
            )

            # Range formatting confined to lines 12..13
            rf_eds = client_nb.request(
                "textDocument/rangeFormatting",
                {"textDocument": {"uri": c2_uri}, "range": {"start": {"line": 12, "character": 0}, "end": {"line": 13, "character": 10}}, "options": {"tabSize": 4, "insertSpaces": True}},
                timeout=20.0,
            ).get("result") or []
            _assert(len(rf_eds) >= 1, f"nb rangeFormatting returned empty edits: {rf_eds}")
            _assert(
                all(e["range"]["start"]["line"] >= 12 and (e["range"]["end"]["line"] < 14 or (e["range"]["end"]["line"] == 14 and e["range"]["end"]["character"] == 0)) for e in rf_eds),
                f"nb rangeFormatting escaped lines 12..13: {rf_eds}",
            )
            nb_rf = _sota_apply_text_edits(c2_txt, rf_eds)
            _assert(nb_rf.splitlines()[0] == "trait NbTrait:" and nb_rf.splitlines()[13] == "    return x", f"nb rangeFormatting edit wrong:\n{nb_rf}")

            # Linked Editing Range (exact [5, 6])
            dbl_pos = _find_pos(c2_txt, "doubled = self.n")
            ler_res = client_nb.request("textDocument/linkedEditingRange", {"textDocument": {"uri": c2_uri}, "position": dbl_pos}).get("result") or {}
            ler_lns = sorted(r["start"]["line"] for r in (ler_res.get("ranges") or []))
            _assert(ler_lns == [dbl_pos["line"], dbl_pos["line"] + 1], f"nb linkedEditingRange offset wrong: {ler_lns} expected {[dbl_pos['line'], dbl_pos['line'] + 1]}")

            # Inlay Hint (exact line set {5, 8, 9, 10}) + resolve (non-null result, no mo-notebook:// leak)
            ih_res = client_nb.request("textDocument/inlayHint", {"textDocument": {"uri": c2_uri}, "range": {"start": {"line": 0, "character": 0}, "end": {"line": max_ln, "character": 0}}}).get("result") or []
            ih_lines = {h["position"]["line"] for h in ih_res}
            _assert(
                len(ih_res) >= 1 and ih_lines.issubset({5, 8, 9, 10}) and (8 in ih_lines or 5 in ih_lines),
                f"nb inlayHint lines wrong: got={sorted(ih_lines)} raw={ih_res}",
            )
            ih_resolved = client_nb.request("inlayHint/resolve", ih_res[0])
            _assert("_error" not in ih_resolved and "error" not in ih_resolved and isinstance(ih_resolved.get("result"), dict), f"nb inlayHint/resolve failed: {ih_resolved}")
            ih_res_obj = ih_resolved["result"]
            ih_has_loc = isinstance(ih_res_obj.get("label"), list) and any(isinstance(p, dict) and p.get("location") for p in ih_res_obj["label"])
            ih_has_tip = bool(ih_res_obj.get("tooltip")) or (
                isinstance(ih_res_obj.get("label"), list) and any(isinstance(p, dict) and p.get("tooltip") for p in ih_res_obj["label"])
            )
            _assert(ih_has_loc or ih_has_tip, f"nb inlayHint/resolve must populate location or tooltip: {ih_resolved}")
            _assert(not _sota_contains_uri_prefix(ih_res_obj, "mo-notebook://"), f"nb inlayHint/resolve leaked mo-notebook://: {ih_resolved}")

            # Code Action (exact line 8 rewrite -> `var typed_n: Int = 42`, zero mo-notebook:// leak)
            tn_pos = _find_pos(c2_txt, "var typed_n = 42")
            ca_res = client_nb.request(
                "textDocument/codeAction",
                {
                    "textDocument": {"uri": c2_uri},
                    "range": {"start": tn_pos, "end": {"line": tn_pos["line"], "character": len("    var typed_n = 42")}},
                    "context": {"diagnostics": [], "only": ["refactor.rewrite"]},
                },
            ).get("result") or []
            _assert(len(ca_res) >= 1, f"expected nb codeAction on var typed_n = 42: {ca_res}")
            nb_ca_act = _sota_first_or_fail(ca_res, lambda a: bool(a.get("edit")), f"nb codeAction missing edit: {ca_res}")
            all_nb_ca_eds = _sota_workspace_edit_all_edits(nb_ca_act.get("edit"))
            _assert(len(all_nb_ca_eds) >= 1, f"nb codeAction edit empty: {nb_ca_act}")
            for u, ed in all_nb_ca_eds:
                _assert(not u.startswith("mo-notebook://"), f"nb codeAction leaked virtual URI: {nb_ca_act}")
                _assert(u == c2_uri and ed["range"]["start"]["line"] == tn_pos["line"], f"nb codeAction edit offset/uri wrong: {u} {ed}")
            nb_ca_after = _sota_apply_text_edits(c2_txt, [e for u, e in all_nb_ca_eds if u == c2_uri])
            _assert("var typed_n: Int = 42" in nb_ca_after.splitlines()[tn_pos["line"]], f"nb codeAction did not annotate line {tn_pos['line']}:\n{nb_ca_after}")

            # Completion
            nb_comp = client_nb.request("textDocument/completion", {"textDocument": {"uri": c2_uri}, "position": _sota_pos_after_u16(c2_txt, "a.")})
            _assert("run_nb" in _completion_labels(nb_comp), f"nb completion missing run_nb: {sorted(_completion_labels(nb_comp))[:20]}")

            # onTypeFormatting on blank line after newly appended block header (non-vacuous len >= 1!)
            c2_ot_txt = c2_txt + "def nb_hdr():\n\n"
            client_nb.notify(
                "notebookDocument/didChange",
                {
                    "notebookDocument": {"uri": nb_uri, "version": 2},
                    "change": {
                        "cells": {
                            "textContent": [
                                {"document": {"uri": c2_uri, "version": 2}, "changes": [{"text": c2_ot_txt}]}
                            ]
                        }
                    },
                },
            )
            _sota_sync(client_nb)
            ot_pos = {"line": 15, "character": 0}
            ot_resp = client_nb.request(
                "textDocument/onTypeFormatting",
                {"textDocument": {"uri": c2_uri}, "position": ot_pos, "ch": "\n", "options": {"tabSize": 4, "insertSpaces": True}},
            )
            _assert("error" not in ot_resp and "_error" not in ot_resp, f"nb onTypeFormatting error: {ot_resp}")
            ot_eds = ot_resp.get("result") or []
            _assert(
                isinstance(ot_eds, list) and len(ot_eds) >= 1 and all(e["range"]["start"]["line"] == 15 for e in ot_eds),
                f"nb onTypeFormatting must emit non-empty edit at cell line 15: {ot_eds}",
            )
            nb_ot_after = _sota_apply_text_edits(c2_ot_txt, ot_eds)
            _assert(nb_ot_after.splitlines()[15] == "    ", f"nb onTypeFormatting did not indent line 15 to 4 spaces: {nb_ot_after!r}")
        finally:
            _assert(client_nb.shutdown() == 0, "notebook WS C/D session exit != 0")

    print("[PASS] test_sota_boundaries_and_notebooks")


def main() -> int:
    test_workspace_parity()
    test_did_change_trivia_shift_parity()
    test_did_change_horizontal_ws_parity()
    test_diff_harness()
    test_live_burst_latency()
    test_wave4_cancel_notebook_and_ws_symbols()
    test_wave4_r4_notebook_bursts()
    test_wave4_r5_phase_b_reopen_and_save()
    test_sota_cli_and_doctor()
    test_sota_capability_negotiation()
    test_sota_zero_flag_discovery_and_config()
    test_sota_lifecycle_ws_b()
    test_sota_hierarchy_ws_c()
    test_sota_codelens_links_formatting_linked_ws_c()
    test_sota_completions_ws_d()
    test_sota_code_actions_inlay_diag_hover_sig_ws_d()
    test_sota_boundaries_and_notebooks()
    return 0


if __name__ == "__main__":
    sys.exit(main())
