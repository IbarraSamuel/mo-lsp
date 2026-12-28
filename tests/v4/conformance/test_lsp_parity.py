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


def main() -> int:
    test_workspace_parity()
    test_did_change_trivia_shift_parity()
    test_did_change_horizontal_ws_parity()
    test_diff_harness()
    test_live_burst_latency()
    test_wave4_cancel_notebook_and_ws_symbols()
    test_wave4_r4_notebook_bursts()
    test_wave4_r5_phase_b_reopen_and_save()
    return 0


if __name__ == "__main__":
    sys.exit(main())
