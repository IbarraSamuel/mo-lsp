#!/usr/bin/env python3
"""End-to-end LSP semantic parity & burst-latency suite against `bin/mo-lsp-v4`."""

from __future__ import annotations

import os
from pathlib import Path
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

    client = LspClient("mo-lsp-v4", [str(DEFAULT_V4_BIN), "-I", str(ws)], os.environ.copy(), ws)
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
    target = REPO_ROOT / "src" / "mo_check" / "sema" / "infer_stmt.mojo"
    if not target.is_file():
        target = REPO_ROOT / "src" / "mo_v4" / "sema_expr" / "check_body.mojo"
    text = target.read_text(encoding="utf-8")
    uri = target.as_uri()
    # Pick a line near the middle with code
    lines = text.splitlines()
    mid = min(len(lines) - 2, max(10, len(lines) // 3))
    client = LspClient("mo-lsp-v4", [str(DEFAULT_V4_BIN), "-I", str(REPO_ROOT / "src")], os.environ.copy(), REPO_ROOT)
    try:
        client.initialize(REPO_ROOT.as_uri(), timeout=25.0)
        client.notify("textDocument/didOpen", {"textDocument": {"uri": uri, "languageId": "mojo", "version": 1, "text": text}})
        client.request("$/sync", {}, timeout=30.0)

        lat_comp: list[float] = []
        lat_dot: list[float] = []
        lat_hov: list[float] = []
        lat_sh: list[float] = []
        lat_ih: list[float] = []
        dot_line = 4510 if len(lines) > 4510 and "solver.eval_ctx." in lines[4510] else mid
        dot_col = lines[dot_line].find("solver.eval_ctx.") + len("solver.eval_ctx.") if "solver.eval_ctx." in lines[dot_line] else 1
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
        print(
            f"[PASS] test_live_burst_latency ({target.name}, {len(lines)} LOC, -O2): "
            f"comp p50={_percentile(lat_comp, 50):.2f}ms p99={_percentile(lat_comp, 99):.2f}ms | "
            f"dot p50={_percentile(lat_dot, 50):.2f}ms p99={_percentile(lat_dot, 99):.2f}ms | "
            f"hov+edit p50={_percentile(lat_hov, 50):.2f}ms p99={_percentile(lat_hov, 99):.2f}ms | "
            f"sig p50={_percentile(lat_sh, 50):.2f}ms p99={_percentile(lat_sh, 99):.2f}ms | "
            f"ih60L p50={_percentile(lat_ih, 50):.2f}ms p99={_percentile(lat_ih, 99):.2f}ms | "
            f"queries p50={_percentile(all_q, 50):.2f}ms p99={_percentile(all_q, 99):.2f}ms"
        )
    finally:
        client.shutdown()


def main() -> int:
    test_workspace_parity()
    test_diff_harness()
    test_live_burst_latency()
    return 0


if __name__ == "__main__":
    sys.exit(main())
