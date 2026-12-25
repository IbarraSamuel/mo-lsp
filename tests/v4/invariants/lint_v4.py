#!/usr/bin/env python3
"""Static architectural invariant linter for `src/mo_v4/`.

Enforces Opus §3-§4 invariants without mutating any repository files:
  1. `layer_dag` (hard): acyclic shallow layer DAG strictly ordered by
     `PREFERRED_LAYER_ORDER` (`tools/v4_layer_cache.py`).
  2. `no_mo_check_imports` (hard): zero `mo_check` imports in `src/mo_v4/` or
     `tests/v4/`.
  3. `no_format_branches` (hard): zero `mojo_source` vs `mojoc_bytecode`
     branches outside `src/mo_v4/mojoc_base/` (allows non-branch filename
     extension predicate `_is_mojo_source_ext`).
  4. `no_hardcoded_stdlib_tables` (hard on banned v3 helpers; warn on large
     `std.*` literal tables/manifests).
  5. `no_silent_depth_caps` (hard on silent `depth > N` returning `True`/pass
     or unwhitelisted caps without `Indeterminate` / diagnostic).
  6. `no_lsp_silent_except` (hard on bare `except:` / `except: pass`; warn on
     `except <var>: _ = <var>` silent swallows in `src/mo_v4/lsp/`).
  7. `upstream_citations` (hard): `# upstream:` citations in every semantic
     layer module (excluding `__init__.mojo`).
  8. `codegen_drift` (hard): `python3 tools/gen_mojoc_decoders.py --check`.
  9. `v3_untouched` (hard): `git diff <base-ref> --stat src/mo_check/` is empty.
 10. `format_check` (opt-in `--format-check`, informational unless
     `--strict-format`): copies `src/mo_v4/` to a temp dir and runs
     `mojo format -q` (since Mojo 1.3.0 has no `--check` flag).

Exits 0 only when every hard invariant passes (and no warnings if
`--strict-warnings` is set).
"""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from v4_layer_cache import (  # noqa: E402
    PREFERRED_LAYER_ORDER,
    discover_layer_dag,
    resolve_mojo_env,
    topo_sort_layers,
)

SEMANTIC_LAYERS = (
    "resolve",
    "sig",
    "interp",
    "sema_infer",
    "sema_traits",
    "sema_overload",
    "sema_expr",
    "lifetimes",
)

IMPORT_LINE_RE = re.compile(
    r"^\s*(?:from\s+(mo_v4\.[A-Za-z0-9_.]+)\s+import|import\s+(mo_v4\.[A-Za-z0-9_.]+))"
)
MO_CHECK_IMPORT_RE = re.compile(
    r"^\s*(?:from|import)\s+mo_check(?:\.|\s|$)"
)
MO_CHECK_REF_RE = re.compile(r"\bmo_check\b")
FORMAT_BRANCH_RE = re.compile(r"\b\w*(?:mojo_source|mojoc_bytecode)\w*\b")
BANNED_STDLIB_HELPER_RE = re.compile(
    r"\b("
    r"_unwrap_known_stdlib_alias_base"
    r"|_unwrap_c_numeric_alias"
    r"|STDLIB_METHOD_TABLE"
    r"|STDLIB_ALIAS_TABLE"
    r"|BUILTIN_METHOD_TABLE"
    r"|KNOWN_STDLIB_ALIASES"
    r"|KNOWN_STDLIB_METHODS"
    r")\b"
)
STD_LITERAL_RE = re.compile(r'"std\.[A-Za-z0-9_.]+"')
DUNDER_EQ_RE = re.compile(
    r'==\s*"__(?:init|del|deinit|copyinit|moveinit|getitem|setitem|len|iter|'
    r'next|add|sub|mul|eq|ne|lt|le|gt|ge|bool|str|repr)__"'
)
DICT_STR_STR_RE = re.compile(r"Dict\s*\[\s*String\s*,\s*String\s*\]")
UPSTREAM_RE = re.compile(r"#\s*upstream:")
DEPTH_CMP_RE = re.compile(
    r"\b(\w*depth\w*)\s*(>=|>|==)\s*([A-Za-z0-9_.]+(?:\([^)]*\))?)"
)
FN_DEF_RE = re.compile(r"^\s*def\s+([A-Za-z0-9_]+)\s*(?:\[|\()")
EXCEPT_HEADER_RE = re.compile(r"^except(?:\s+([A-Za-z_][A-Za-z0-9_]*))?\s*:$")

# Non-branch identifier allowlist for check 3.
FORMAT_BRANCH_ALLOWLIST: dict[tuple[str, str], str] = {
    (
        "src/mo_v4/resolve/module_loader.mojo",
        "_is_mojo_source_ext",
    ): "filename extension predicate (.mojo / .🔥), not a source-vs-bytecode branch",
}

# Soundness-preserving or display/cycle/parser guards for check 5.
# Keyed by (rel_path, enclosing_fn). Deliberately excludes guards that
# fabricate `True`/pass (exclusivity.mojo:445) or suppress dangling-local
# errors (check_lifetimes.mojo:167) without `Indeterminate` or diagnostic.
DEPTH_GUARD_ALLOWLIST: dict[tuple[str, str], str] = {
    ("src/mo_v4/cli/main.mojo", "parse_cli_args"): "CLI --max-expr-nesting-depth flag range validation",
    ("src/mo_v4/core_ir/types.mojo", "format_type"): "display formatter truncation ('...')",
    ("src/mo_v4/interp/eval.mojo", "_lift_param_expr_dag"): "returns ParamExprId.INVALID; caller eval.mojo:1232 returns Indeterminate(UNSUPPORTED_OP)",
    ("src/mo_v4/interp/instantiate.mojo", "_lift_and_subst_constraint_expr"): "returns ParamExprId.INVALID; caller instantiate.mojo:420 records Indeterminate(UNSUPPORTED_OP)",
    ("src/mo_v4/interp/value.mojo", "write_canonical_bytes"): "serialization cycle guard (sentinel 0xFF tag)",
    ("src/mo_v4/interp/value.mojo", "values_equal"): "conservative non-equality (returns False, never fabricates True)",
    ("src/mo_v4/interp/value.mojo", "format_value"): "display formatter truncation ('...')",
    ("src/mo_v4/interp/value.mojo", "read_canonical_value"): "returns None on truncated/cyclic serialized blob",
    ("src/mo_v4/lifetimes/origins.mojo", "_same_origin_modulo_mut"): "conservative non-equality (returns False, never fabricates True)",
    ("src/mo_v4/lifetimes/origins.mojo", "_origin_covers_impl"): "returns AnalysisResult.indeterminate(FUEL_EXHAUSTED)",
    ("src/mo_v4/lsp/json.mojo", "_write_node_bytes"): "JSON serializer recursion guard (writes null)",
    ("src/mo_v4/lsp/json.mojo", "_parse_value"): "JSON parser returns error ('JSON nesting depth exceeded')",
    ("src/mo_v4/lsp/protocol.mojo", "_write_doc_symbol_node"): "documentSymbol outline recursion safety cap",
    ("src/mo_v4/mojoc_base/base_image.mojo", "format_param_expr"): "display formatter cycle guard ('')",
    ("src/mo_v4/mojoc_base/base_image.mojo", "format_type"): "display formatter cycle guard ('')",
    ("src/mo_v4/mojoc_base/lower.mojo", "_format_core_type"): "display formatter cycle guard ('')",
    ("src/mo_v4/mojoc_base/lower.mojo", "_format_param_expr_full"): "display formatter cycle guard ('')",
    ("src/mo_v4/mojoc_base/lower.mojo", "_format_type_for_value"): "decoder display-name cycle guard ('')",
    ("src/mo_v4/mojoc_base/lower.mojo", "_lower_param_attr_to_expr"): "returns ParamExprId.INVALID on cyclic MLIR attr",
    ("src/mo_v4/mojoc_base/lower.mojo", "_lower_type_to_id"): "returns ERROR_TYPE_ID on cyclic MLIR type",
    ("src/mo_v4/mojoc_base/lower.mojo", "_resolve_callee_attr_to_decl"): "returns DeclId.INVALID on cyclic MLIR attr",
    ("src/mo_v4/mojoc_base/lower.mojo", "_lower_ir_region_into"): "MLIR bytecode sub-region nesting cycle guard",
    ("src/mo_v4/mojoc_base/lower.mojo", "_lower_ir_region_cursor"): "MLIR bytecode sub-region nesting cycle guard",
    ("src/mo_v4/mojoc_base/mlir_bytecode.mojo", "_skip_region"): "raises Error('MLIR bytecode: region nesting depth exceeded')",
    ("src/mo_v4/query_db/engine.mojo", "enter_depth"): "trips QueryBudget exhausted -> Indeterminate",
    ("src/mo_v4/resolve/module_loader.mojo", "_walk_mojo_files"): "filesystem directory-walk symlink cycle guard",
    ("src/mo_v4/sema_expr/check_body.mojo", "_rewrite_self_members_in_type"): "type-alias Self.X rewrite cycle guard (returns unexpanded)",
    ("src/mo_v4/sema_expr/check_body.mojo", "_eval_const_unary"): "returns ComptimeValue.indeterminate(SYMBOLIC_PARAM)",
    ("src/mo_v4/sig/printer.mojo", "_format_param_expr_core"): "display formatter cycle guard ('')",
    ("src/mo_v4/sig/printer.mojo", "print_type_name"): "display formatter truncation ('...' / '')",
    ("src/mo_v4/syntax/lexer.mojo", "_skip_interp_expr"): "returns FLAG_UNCLOSED_STR diagnostic flag",
    ("src/mo_v4/syntax/parser.mojo", "_structure_expr_tokens"): "emits E_EXPR_TOO_DEEP diagnostic",
}

EXPLICIT_DIAG_MARKERS = (
    "E_EXPR_TOO_DEEP",
    "mark_indeterminate",
    "indeterminate(",
    "FUEL_EXHAUSTED",
    "TOO_COMPLEX",
    "too_complex(",
    "NAME_CONV_INDETERMINATE",
    "raise Error",
    "FLAG_UNCLOSED_STR",
    "_trip_exhausted",
    "_emit_expr_too_deep",
    "_fail(",
)

SCANNER_DEPTH_EXCLUDES = (
    "bracket",
    "paren",
    "brace",
    "delim",
    "loop_depth",
    "try_depth",
    "except_depth",
    "block_depth",
    "pdepth",
    "bdepth",
    "c_depth",
    "p_depth",
    "dom_depth",
    "header_depth",
    "current_depth",
    "scope_depth",
    "nesting",
)


@dataclass
class CheckResult:
    name: str
    status: str  # PASS | WARN | FAIL | SKIP
    hard: bool
    summary: str
    details: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "status": self.status,
            "hard": self.hard,
            "summary": self.summary,
            "details": self.details,
            "metrics": self.metrics,
        }


def strip_mojo_comments_and_docstrings(text: str) -> list[str]:
    """Return code lines aligned 1-to-1 with original line numbers.

    Blanks out `# ...` comments and triple-quoted docstrings/strings while
    preserving line count and keeping single-line quoted literals intact for
    string-literal checks.
    """
    out: list[str] = []
    in_triple: str | None = None
    for raw in text.splitlines():
        i = 0
        n = len(raw)
        buf: list[str] = []
        quote: str | None = None
        while i < n:
            if in_triple is not None:
                if raw.startswith(in_triple, i):
                    i += 3
                    in_triple = None
                else:
                    i += 1
                continue
            ch = raw[i]
            if quote is not None:
                buf.append(ch)
                if ch == "\\" and i + 1 < n:
                    buf.append(raw[i + 1])
                    i += 2
                    continue
                if ch == quote:
                    quote = None
                i += 1
                continue
            if ch == "#":
                break
            if raw.startswith('"""', i) or raw.startswith("'''", i):
                delim = raw[i : i + 3]
                close = raw.find(delim, i + 3)
                if close != -1:
                    i = close + 3
                else:
                    in_triple = delim
                    i = n
                continue
            if ch in ('"', "'"):
                quote = ch
                buf.append(ch)
                i += 1
                continue
            buf.append(ch)
            i += 1
        out.append("".join(buf))
    return out


def strip_all_strings_and_comments(text: str) -> list[str]:
    """Strip `#` comments, triple-quoted strings, and string literal contents."""
    out: list[str] = []
    in_triple: str | None = None
    for raw in text.splitlines():
        i = 0
        n = len(raw)
        buf: list[str] = []
        quote: str | None = None
        while i < n:
            if in_triple is not None:
                if raw.startswith(in_triple, i):
                    i += 3
                    in_triple = None
                else:
                    i += 1
                continue
            ch = raw[i]
            if quote is not None:
                if ch == "\\" and i + 1 < n:
                    i += 2
                    continue
                if ch == quote:
                    quote = None
                i += 1
                continue
            if ch == "#":
                break
            if raw.startswith('"""', i) or raw.startswith("'''", i):
                delim = raw[i : i + 3]
                close = raw.find(delim, i + 3)
                if close != -1:
                    i = close + 3
                else:
                    in_triple = delim
                    i = n
                continue
            if ch in ('"', "'"):
                quote = ch
                buf.append('""')
                i += 1
                continue
            buf.append(ch)
            i += 1
        out.append("".join(buf))
    return out


def iter_mojo_files(base: Path) -> list[Path]:
    if not base.is_dir():
        return []
    files = [p for p in base.rglob("*") if p.is_file() and p.suffix in (".mojo", ".🔥")]
    return sorted(files)


def find_enclosing_fn(lines: list[str], line_idx: int) -> str:
    """Return nearest enclosing `def <name>(` above `line_idx` (0-based)."""
    for idx in range(line_idx, -1, -1):
        m = FN_DEF_RE.match(lines[idx])
        if m:
            return m.group(1)
    return "<module>"


def find_cycles(dag: dict[str, list[str]]) -> list[list[str]]:
    state: dict[str, int] = {}  # 0=unvisited, 1=visiting, 2=done
    stack: list[str] = []
    cycles: list[list[str]] = []

    def dfs(node: str) -> None:
        state[node] = 1
        stack.append(node)
        for nxt in dag.get(node, ()):
            st = state.get(nxt, 0)
            if st == 1:
                pos = stack.index(nxt)
                cycles.append(stack[pos:] + [nxt])
            elif st == 0:
                dfs(nxt)
        stack.pop()
        state[node] = 2

    for n in sorted(dag):
        if state.get(n, 0) == 0:
            dfs(n)
    return cycles


def check_layer_dag(repo_root: Path) -> CheckResult:
    src_dir = repo_root / "src"
    ns_dir = src_dir / "mo_v4"
    dag = discover_layer_dag(src_dir)
    if not dag:
        return CheckResult(
            "layer_dag", "FAIL", True, "no layers found under src/mo_v4/"
        )

    order_index = {name: idx for idx, name in enumerate(PREFERRED_LAYER_ORDER)}
    unknown_layers = sorted(l for l in dag if l not in order_index)
    backward_edges: list[str] = []
    self_upward_edges: list[str] = []
    edge_count = 0

    # Also verify raw imports in every file (including comments stripped &
    # self-layer absolute imports such as `from mo_v4.<layer>.sub import ...`).
    for layer in sorted(dag):
        layer_dir = ns_dir / layer
        for fpath in iter_mojo_files(layer_dir):
            rel = fpath.relative_to(repo_root).as_posix()
            code_lines = strip_all_strings_and_comments(
                fpath.read_text(encoding="utf-8", errors="replace")
            )
            for lineno, line in enumerate(code_lines, 1):
                m = IMPORT_LINE_RE.match(line)
                if not m:
                    continue
                target_mod = m.group(1) or m.group(2)
                parts = target_mod.split(".")
                if len(parts) < 2:
                    continue
                dst_layer = parts[1]
                if dst_layer == layer:
                    continue
                if dst_layer not in order_index:
                    backward_edges.append(
                        f"{rel}:{lineno}: {layer} -> {dst_layer} (unknown target layer)"
                    )
                    continue
                if layer in order_index and order_index[dst_layer] >= order_index[layer]:
                    backward_edges.append(
                        f"{rel}:{lineno}: {layer}[{order_index[layer]}] imports "
                        f"{dst_layer}[{order_index[dst_layer]}] (violates strict layer order)"
                    )

    for layer, deps in sorted(dag.items()):
        for dep in deps:
            edge_count += 1
            if dep == layer:
                self_upward_edges.append(f"{layer} -> {dep}")

    cycles = find_cycles(dag)
    topo_err: str | None = None
    topo_order: list[str] = []
    try:
        topo_order = topo_sort_layers(dag)
    except RuntimeError as exc:
        topo_err = str(exc)

    details: list[str] = []
    for l in unknown_layers:
        details.append(f"layer missing from PREFERRED_LAYER_ORDER: {l}")
    for c in cycles:
        details.append(f"cycle detected: {' -> '.join(c)}")
    if topo_err and not cycles:
        details.append(topo_err)
    details.extend(self_upward_edges)
    details.extend(backward_edges)

    ok = not (unknown_layers or cycles or topo_err or self_upward_edges or backward_edges)
    summary = (
        f"{len(dag)} layers, {edge_count} cross-layer deps, "
        f"{len(cycles)} cycles, {len(backward_edges)} order violations"
    )
    if ok:
        summary += " (all deps strictly target lower-rank layers in PREFERRED_LAYER_ORDER)"
    return CheckResult(
        "layer_dag",
        "PASS" if ok else "FAIL",
        True,
        summary,
        details=details,
        metrics={
            "layers": len(dag),
            "edges": edge_count,
            "cycles": len(cycles),
            "unknown_layers": unknown_layers,
            "order_violations": len(backward_edges),
            "topo_order": topo_order,
            "dag": dag,
        },
    )


def check_no_mo_check_imports(repo_root: Path) -> CheckResult:
    violations: list[str] = []
    non_import_mentions: list[str] = []
    for rel_root in ("src/mo_v4", "tests/v4"):
        base = repo_root / rel_root
        if not base.is_dir():
            continue
        for fpath in sorted(base.rglob("*")):
            if not fpath.is_file() or fpath.suffix not in (".mojo", ".🔥", ".py"):
                continue
            rel = fpath.relative_to(repo_root).as_posix()
            raw = fpath.read_text(encoding="utf-8", errors="replace")
            if fpath.suffix == ".py":
                code_lines = [
                    line.split("#", 1)[0] for line in raw.splitlines()
                ]
                code_no_str = code_lines
            else:
                code_lines = strip_mojo_comments_and_docstrings(raw)
                code_no_str = strip_all_strings_and_comments(raw)
            for lineno, (line, bare) in enumerate(zip(code_lines, code_no_str), 1):
                if MO_CHECK_IMPORT_RE.match(bare):
                    violations.append(f"{rel}:{lineno}: {line.strip()}")
                elif rel_root == "src/mo_v4" and MO_CHECK_REF_RE.search(bare):
                    violations.append(f"{rel}:{lineno}: code ref: {line.strip()}")
                elif MO_CHECK_REF_RE.search(line) and "src/mo_check" in line:
                    non_import_mentions.append(f"{rel}:{lineno}: {line.strip()}")
    details = violations + [f"(info, corpus path string) {m}" for m in non_import_mentions]
    status = "FAIL" if violations else "PASS"
    summary = (
        f"{len(violations)} mo_check imports/code refs in src/mo_v4 & tests/v4 "
        f"({len(non_import_mentions)} corpus-path string mentions)"
    )
    return CheckResult(
        "no_mo_check_imports",
        status,
        True,
        summary,
        details=details,
        metrics={
            "violations": len(violations),
            "corpus_path_mentions": len(non_import_mentions),
        },
    )


def check_no_format_branches(repo_root: Path) -> CheckResult:
    ns_dir = repo_root / "src" / "mo_v4"
    mojoc_dir = ns_dir / "mojoc_base"
    violations: list[str] = []
    allowlisted: list[str] = []
    for fpath in iter_mojo_files(ns_dir):
        if mojoc_dir in fpath.parents:
            continue
        rel = fpath.relative_to(repo_root).as_posix()
        code_lines = strip_mojo_comments_and_docstrings(
            fpath.read_text(encoding="utf-8", errors="replace")
        )
        for lineno, line in enumerate(code_lines, 1):
            matches = FORMAT_BRANCH_RE.findall(line)
            for ident in matches:
                reason = FORMAT_BRANCH_ALLOWLIST.get((rel, ident))
                if reason:
                    allowlisted.append(f"{rel}:{lineno}: {ident} ({reason})")
                else:
                    violations.append(f"{rel}:{lineno}: {ident} :: {line.strip()}")
    details = violations + [f"(allowlisted) {a}" for a in allowlisted]
    summary = (
        f"{len(violations)} mojo_source/mojoc_bytecode branch hits outside mojoc_base/ "
        f"({len(allowlisted)} allowlisted filename-helper refs)"
    )
    return CheckResult(
        "no_format_branches",
        "FAIL" if violations else "PASS",
        True,
        summary,
        details=details,
        metrics={
            "violations": len(violations),
            "allowlisted": len(allowlisted),
        },
    )


def check_no_hardcoded_stdlib_tables(repo_root: Path) -> CheckResult:
    ns_dir = repo_root / "src" / "mo_v4"
    banned_hits: list[str] = []
    warn_tables: list[str] = []
    dict_hits: list[str] = []

    for fpath in iter_mojo_files(ns_dir):
        if "generated" in fpath.parts:
            continue
        rel = fpath.relative_to(repo_root).as_posix()
        raw = fpath.read_text(encoding="utf-8", errors="replace")
        code_lines = strip_mojo_comments_and_docstrings(raw)

        cur_fn = "<module>"
        fn_start = 1
        std_literals = 0
        dunder_eqs = 0

        def flush_fn() -> None:
            if std_literals >= 10 or dunder_eqs >= 10:
                warn_tables.append(
                    f"{rel}:{fn_start}: {cur_fn}() has {std_literals} 'std.*' literals, "
                    f"{dunder_eqs} dunder comparisons"
                )

        for lineno, line in enumerate(code_lines, 1):
            m_ban = BANNED_STDLIB_HELPER_RE.search(line)
            if m_ban:
                banned_hits.append(f"{rel}:{lineno}: {m_ban.group(1)} :: {line.strip()}")

            m_fn = FN_DEF_RE.match(line)
            if m_fn:
                flush_fn()
                cur_fn = m_fn.group(1)
                fn_start = lineno
                std_literals = 0
                dunder_eqs = 0

            std_literals += len(STD_LITERAL_RE.findall(line))
            dunder_eqs += len(DUNDER_EQ_RE.findall(line))

            if DICT_STR_STR_RE.search(line) and re.search(
                r"(?:stdlib|builtin|method|c_num)", line, re.I
            ):
                dict_hits.append(f"{rel}:{lineno}: {line.strip()}")
            if re.search(r'\[\s*"std\.[A-Za-z0-9_.]+"\s*\]\s*=\s*"', line):
                dict_hits.append(f"{rel}:{lineno}: {line.strip()}")
        flush_fn()

    details = (
        [f"FAIL banned helper: {h}" for h in banned_hits]
        + [f"WARN table: {w}" for w in warn_tables]
        + [f"WARN dict: {d}" for d in dict_hits]
    )
    if banned_hits:
        status = "FAIL"
    elif warn_tables or dict_hits:
        status = "WARN"
    else:
        status = "PASS"
    summary = (
        f"{len(banned_hits)} banned legacy helpers, "
        f"{len(warn_tables)} large std.* / dunder tables, "
        f"{len(dict_hits)} suspicious literal Dict tables"
    )
    return CheckResult(
        "no_hardcoded_stdlib_tables",
        status,
        True,
        summary,
        details=details,
        metrics={
            "banned_helpers": len(banned_hits),
            "warn_tables": len(warn_tables),
            "dict_hits": len(dict_hits),
        },
    )


def _extract_if_branch_body(raw_lines: list[str], idx: int) -> str:
    """Return lines belonging to the `if` branch starting at `idx` (handles multi-line header)."""
    if_indent = len(raw_lines[idx]) - len(raw_lines[idx].lstrip())
    header_end = idx
    # Advance past multi-line `if (...) :` header if needed.
    for j in range(idx, min(len(raw_lines), idx + 6)):
        stripped = raw_lines[j].split("#", 1)[0].rstrip()
        if stripped.endswith(":"):
            header_end = j
            break
    body_lines: list[str] = []
    for j in range(header_end + 1, min(len(raw_lines), header_end + 12)):
        cand = raw_lines[j]
        cs = cand.strip()
        if not cs or cs.startswith("#"):
            continue
        if len(cand) - len(cand.lstrip()) <= if_indent:
            break
        body_lines.append(cs)
    return "\n".join(body_lines)


def _classify_depth_guard(
    rel: str, fn_name: str, body_window: str
) -> tuple[str, str]:
    """Classify a `depth > N` guard as FAIL, WHITELISTED, or SOUND."""
    has_diag = any(marker in body_window for marker in EXPLICIT_DIAG_MARKERS)
    returns_bare_true = bool(re.search(r"\breturn\s+True\b", body_window))
    if returns_bare_true and not has_diag:
        return ("FAIL", "returns True/pass silently without Indeterminate or diagnostic")
    reason = DEPTH_GUARD_ALLOWLIST.get((rel, fn_name))
    if reason is not None:
        return ("WHITELISTED", reason)
    if has_diag:
        return ("SOUND", "emits explicit Indeterminate / diagnostic / raise")
    return ("FAIL", "unwhitelisted depth cap without Indeterminate or diagnostic")


def check_no_silent_depth_caps(repo_root: Path) -> CheckResult:
    ns_dir = repo_root / "src" / "mo_v4"
    hard_fails: list[str] = []
    sound_guards: list[str] = []
    whitelisted_guards: list[str] = []
    notes: list[str] = []
    seen_sites: set[tuple[str, int]] = set()

    for fpath in iter_mojo_files(ns_dir):
        rel = fpath.relative_to(repo_root).as_posix()
        raw_lines = fpath.read_text(encoding="utf-8", errors="replace").splitlines()
        code_lines = strip_all_strings_and_comments("\n".join(raw_lines))

        for idx, line in enumerate(code_lines):
            lineno = idx + 1
            for m in DEPTH_CMP_RE.finditer(line):
                var, op, rhs = m.group(1), m.group(2), m.group(3)
                if rhs in ("0", "1", "UInt32(0)", "UInt8(0)") and op in ("==", ">", ">="):
                    continue
                if rhs == "UInt32.max":
                    continue
                if any(ex in var for ex in SCANNER_DEPTH_EXCLUDES):
                    continue
                # Skip equality checks against another record's `.depth` field,
                # `scope_depth`, or `len(...)`.
                if op == "==" and (
                    ".depth" in line or "scope_depth" in line or rhs.startswith("len")
                ):
                    continue
                if op == ">=" and (rhs == "len" or rhs.startswith("len(")):
                    continue
                if (rel, lineno) in seen_sites:
                    continue
                seen_sites.add((rel, lineno))

                fn_name = find_enclosing_fn(code_lines, idx)
                branch_body = _extract_if_branch_body(raw_lines, idx)
                cat, reason = _classify_depth_guard(rel, fn_name, branch_body)
                entry = f"{rel}:{lineno} ({fn_name}): `{raw_lines[idx].strip()}` -- {reason}"
                if cat == "FAIL":
                    hard_fails.append(entry)
                elif cat == "SOUND":
                    sound_guards.append(entry)
                else:
                    whitelisted_guards.append(entry)
                # Highlight hidden hard cap lower than configurable max_expr_nesting_depth.
                if (
                    "max_expr_nesting_depth" in line
                    and re.search(r"\bexpr_depth\s*>=\s*128\b", line)
                ):
                    notes.append(
                        f"{rel}:{lineno} ({fn_name}): hard cap 128 < DEFAULT_MAX_EXPR_NESTING_DEPTH(1000) "
                        "(marks Indeterminate without E_EXPR_TOO_DEEP between 128..999)"
                    )

    details = (
        [f"FAIL {x}" for x in hard_fails]
        + [f"NOTE {x}" for x in notes]
        + [f"OK(sound) {x}" for x in sound_guards]
        + [f"OK(allowlisted) {x}" for x in whitelisted_guards]
    )
    summary = (
        f"{len(hard_fails)} silent/unwhitelisted depth caps, "
        f"{len(sound_guards)} explicit-diag/Indeterminate guards, "
        f"{len(whitelisted_guards)} allowlisted safety/display guards"
    )
    return CheckResult(
        "no_silent_depth_caps",
        "FAIL" if hard_fails else ("WARN" if notes else "PASS"),
        True,
        summary,
        details=details,
        metrics={
            "hard_fails": len(hard_fails),
            "sound_guards": len(sound_guards),
            "whitelisted_guards": len(whitelisted_guards),
            "notes": len(notes),
        },
    )


def check_no_lsp_silent_except(repo_root: Path) -> CheckResult:
    lsp_dir = repo_root / "src" / "mo_v4" / "lsp"
    hard_fails: list[str] = []
    warn_swallows: list[str] = []
    info_breaks: list[str] = []
    total_excepts = 0

    for fpath in iter_mojo_files(lsp_dir):
        rel = fpath.relative_to(repo_root).as_posix()
        raw_lines = fpath.read_text(encoding="utf-8", errors="replace").splitlines()
        code_lines = strip_mojo_comments_and_docstrings("\n".join(raw_lines))

        for idx, line in enumerate(code_lines):
            stripped = line.strip()
            m = EXCEPT_HEADER_RE.match(stripped)
            if not m:
                continue
            total_excepts += 1
            var_name = m.group(1)
            indent = len(line) - len(line.lstrip())
            body: list[str] = []
            for j in range(idx + 1, len(code_lines)):
                cand = code_lines[j]
                cs = cand.strip()
                if not cs:
                    continue
                if len(cand) - len(cand.lstrip()) <= indent:
                    break
                body.append(cs)

            if not body or body == ["pass"]:
                hard_fails.append(f"{rel}:{idx + 1}: `{stripped}` -> {body or ['<empty>']}")
                continue
            if var_name is None:
                # Bare `except:` without binding
                has_action = any(
                    tok in " ".join(body)
                    for tok in ("raise", "return", "_log_stderr", "print(", "break", "continue")
                )
                if not has_action:
                    hard_fails.append(f"{rel}:{idx + 1}: bare `{stripped}` -> {body}")
                continue
            if body == [f"_ = {var_name}"]:
                # Check if next non-empty line at enclosing indent is an immediate `break`
                # (e.g., nested `try: ch.send(...) except send_err: _ = send_err` followed by `break`).
                next_outer = ""
                for j in range(idx + 1, len(code_lines)):
                    cand = code_lines[j]
                    cs = cand.strip()
                    if not cs:
                        continue
                    if len(cand) - len(cand.lstrip()) <= indent:
                        next_outer = cs
                        break
                if next_outer == "break":
                    info_breaks.append(
                        f"{rel}:{idx + 1}: `{stripped}` -> `_ = {var_name}` followed by outer `break`"
                    )
                else:
                    warn_swallows.append(
                        f"{rel}:{idx + 1}: `{stripped}` -> silent `_ = {var_name}`"
                    )
            elif body[0] == f"_ = {var_name}" and body[-1] == "break":
                info_breaks.append(
                    f"{rel}:{idx + 1}: `{stripped}` -> {body} (exit loop on error)"
                )
            elif body[0] == f"_ = {var_name}" and any(
                b.startswith("return ") for b in body
            ):
                warn_swallows.append(
                    f"{rel}:{idx + 1}: `{stripped}` -> {body} (no log before return)"
                )

    details = (
        [f"FAIL {x}" for x in hard_fails]
        + [f"WARN {x}" for x in warn_swallows]
        + [f"INFO {x}" for x in info_breaks]
    )
    if hard_fails:
        status = "FAIL"
    elif warn_swallows:
        status = "WARN"
    else:
        status = "PASS"
    summary = (
        f"{total_excepts} except blocks in src/mo_v4/lsp/: "
        f"{len(hard_fails)} bare/pass, {len(warn_swallows)} silent `_ = err`, "
        f"{len(info_breaks)} transport loop-break handlers"
    )
    return CheckResult(
        "no_lsp_silent_except",
        status,
        True,
        summary,
        details=details,
        metrics={
            "total_excepts": total_excepts,
            "hard_fails": len(hard_fails),
            "warn_swallows": len(warn_swallows),
            "info_breaks": len(info_breaks),
        },
    )


def check_upstream_citations(repo_root: Path) -> CheckResult:
    ns_dir = repo_root / "src" / "mo_v4"
    missing: list[str] = []
    per_layer: dict[str, dict[str, int]] = {}
    total_modules = 0
    cited_modules = 0
    total_refs = 0

    for layer in SEMANTIC_LAYERS:
        layer_dir = ns_dir / layer
        l_total = 0
        l_cited = 0
        l_refs = 0
        for fpath in iter_mojo_files(layer_dir):
            if fpath.name in ("__init__.mojo", "__init__.🔥"):
                continue
            rel = fpath.relative_to(repo_root).as_posix()
            text = fpath.read_text(encoding="utf-8", errors="replace")
            cnt = len(UPSTREAM_RE.findall(text))
            l_total += 1
            total_modules += 1
            l_refs += cnt
            total_refs += cnt
            if cnt > 0:
                l_cited += 1
                cited_modules += 1
            else:
                missing.append(rel)
        per_layer[layer] = {"cited": l_cited, "total": l_total, "refs": l_refs}

    details = [f"MISSING # upstream:: {m}" for m in missing]
    for layer, st in per_layer.items():
        details.append(f"layer {layer:<14}: {st['cited']}/{st['total']} files cited ({st['refs']} refs)")
    summary = (
        f"{cited_modules}/{total_modules} semantic modules have `# upstream:` "
        f"({total_refs} total citations, {len(missing)} missing)"
    )
    return CheckResult(
        "upstream_citations",
        "FAIL" if missing else "PASS",
        True,
        summary,
        details=details,
        metrics={
            "cited_modules": cited_modules,
            "total_modules": total_modules,
            "total_refs": total_refs,
            "missing": missing,
            "per_layer": per_layer,
        },
    )


def check_codegen_drift(repo_root: Path) -> CheckResult:
    script = repo_root / "tools" / "gen_mojoc_decoders.py"
    if not script.is_file():
        return CheckResult("codegen_drift", "FAIL", True, f"missing {script}")
    proc = subprocess.run(
        [sys.executable, str(script), "--check"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    out = (proc.stdout + proc.stderr).strip()
    details = out.splitlines()[:20] if out else []
    ok = proc.returncode == 0
    return CheckResult(
        "codegen_drift",
        "PASS" if ok else "FAIL",
        True,
        out.splitlines()[0] if out else f"exit code {proc.returncode}",
        details=details if not ok else [],
        metrics={"exit_code": proc.returncode},
    )


def check_v3_untouched(repo_root: Path, base_ref: str) -> CheckResult:
    proc = subprocess.run(
        ["git", "diff", base_ref, "--stat", "src/mo_check/"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout).strip()
        return CheckResult(
            "v3_untouched",
            "FAIL",
            True,
            f"git diff {base_ref} failed (rc={proc.returncode}): {err}",
            metrics={"base_ref": base_ref, "exit_code": proc.returncode},
        )
    diff_out = proc.stdout.strip()
    ok = diff_out == ""
    summary = (
        f"src/mo_check/ identical to {base_ref}"
        if ok
        else f"src/mo_check/ modified relative to {base_ref}"
    )
    return CheckResult(
        "v3_untouched",
        "PASS" if ok else "FAIL",
        True,
        summary,
        details=diff_out.splitlines() if not ok else [],
        metrics={"base_ref": base_ref, "empty": ok},
    )


def check_format(repo_root: Path, strict: bool) -> CheckResult:
    """Check `mojo format` diff on a temp copy (Mojo 1.3.0 lacks `--check`)."""
    try:
        mojo_bin, env = resolve_mojo_env(repo_root)
    except RuntimeError as exc:
        return CheckResult(
            "format_check",
            "FAIL" if strict else "WARN",
            strict,
            str(exc),
        )
    src_ns = repo_root / "src" / "mo_v4"
    with tempfile.TemporaryDirectory(prefix="mo_v4_fmt_check_") as td:
        tmp_ns = Path(td) / "mo_v4"
        shutil.copytree(src_ns, tmp_ns)
        proc = subprocess.run(
            [mojo_bin, "format", "-q", str(tmp_ns)],
            cwd=repo_root,
            env=env,
            capture_output=True,
            text=True,
            check=False,
            timeout=120,
        )
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout).strip()
            return CheckResult(
                "format_check",
                "FAIL" if strict else "WARN",
                strict,
                f"mojo format failed (rc={proc.returncode}): {err[:200]}",
                metrics={"exit_code": proc.returncode},
            )
        drifted: list[str] = []
        total = 0
        for orig in iter_mojo_files(src_ns):
            total += 1
            rel_in = orig.relative_to(src_ns)
            formatted = tmp_ns / rel_in
            if not formatted.is_file() or orig.read_bytes() != formatted.read_bytes():
                drifted.append((Path("src/mo_v4") / rel_in).as_posix())
    status = "PASS" if not drifted else ("FAIL" if strict else "WARN")
    summary = (
        f"{len(drifted)}/{total} files differ from `mojo format` "
        "(checked via temp copy; mojo 1.3.0 has no native --check)"
    )
    return CheckResult(
        "format_check",
        status,
        strict,
        summary,
        details=drifted[:50] + ([f"... ({len(drifted) - 50} more)"] if len(drifted) > 50 else []),
        metrics={"drifted_files": len(drifted), "total_files": total},
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Static Opus §3-§4 architectural invariant linter for src/mo_v4/"
    )
    parser.add_argument(
        "--base-ref",
        default="b929c71",
        help="Git ref for v3 untouched check (default: b929c71)",
    )
    parser.add_argument(
        "--format-check",
        action="store_true",
        help="Run opt-in `mojo format` drift check on a temp copy of src/mo_v4/",
    )
    parser.add_argument(
        "--strict-format",
        action="store_true",
        help="Treat --format-check drift as a hard failure",
    )
    parser.add_argument(
        "--strict-warnings",
        action="store_true",
        help="Exit 1 on WARN findings as well as FAIL findings",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Write structured JSON report to this path",
    )
    parser.add_argument(
        "-q", "--quiet", action="store_true", help="Omit passing detail lines"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    t0 = time.monotonic()

    results: list[CheckResult] = [
        check_layer_dag(REPO_ROOT),
        check_no_mo_check_imports(REPO_ROOT),
        check_no_format_branches(REPO_ROOT),
        check_no_hardcoded_stdlib_tables(REPO_ROOT),
        check_no_silent_depth_caps(REPO_ROOT),
        check_no_lsp_silent_except(REPO_ROOT),
        check_upstream_citations(REPO_ROOT),
        check_codegen_drift(REPO_ROOT),
        check_v3_untouched(REPO_ROOT, args.base_ref),
    ]
    if args.format_check:
        results.append(check_format(REPO_ROOT, strict=args.strict_format))

    wall_s = round(time.monotonic() - t0, 3)
    hard_failures = [r for r in results if r.hard and r.status == "FAIL"]
    warnings = [r for r in results if r.status == "WARN"]
    passed = [r for r in results if r.status == "PASS"]

    print(f"mo-lsp v4 Architectural Invariant Report ({wall_s:.3f}s)")
    print("=" * 72)
    for r in results:
        tag = f"[{r.status:4s}]"
        kind = "hard" if r.hard else "info"
        print(f"{tag} ({kind}) {r.name:<28} {r.summary}")
        if r.details and not (args.quiet and r.status == "PASS"):
            for d in r.details:
                print(f"       - {d}")
    print("=" * 72)
    print(
        f"Summary: {len(passed)} PASS, {len(warnings)} WARN, "
        f"{len(hard_failures)} HARD FAIL (total {len(results)} checks)"
    )

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "repo_root": str(REPO_ROOT),
            "base_ref": args.base_ref,
            "wall_time_s": wall_s,
            "summary": {
                "total": len(results),
                "pass": len(passed),
                "warn": len(warnings),
                "hard_fail": len(hard_failures),
            },
            "checks": [r.to_dict() for r in results],
        }
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    if hard_failures:
        return 1
    if args.strict_warnings and warnings:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
