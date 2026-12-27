#!/usr/bin/env python3
"""Extract, inspect, and compare canonical `mojo doc` golden snapshots."""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

try:
    from v4_layer_cache import get_mojo_version, resolve_env_dir, resolve_mojo_env
except ImportError:  # pragma: no cover - fallback when copied standalone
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

    def get_mojo_version(mojo_bin: str, env: dict[str, str], repo_root: Path) -> str:
        proc = subprocess.run(
            [mojo_bin, "--version"],
            cwd=repo_root,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        return proc.stdout.strip() if proc.returncode == 0 else "unknown"

    def resolve_env_dir(mojo_bin: str, env: dict[str, str]) -> str:
        return os.path.realpath(
            env.get("CONDA_PREFIX") or str(Path(mojo_bin).resolve().parent.parent)
        )


def _norm_str(val: Any) -> str:
    return "" if val is None else str(val)


def _norm_bool(val: Any) -> bool:
    return bool(val) if val is not None else False


def _norm_param(node: dict[str, Any], keep_docs: bool = False) -> dict[str, Any]:
    traits = []
    for tr in node.get("traits") or []:
        if isinstance(tr, dict):
            traits.append({
                "type": _norm_str(tr.get("type")),
                "path": _norm_str(tr.get("path")),
            })
        else:
            traits.append({"type": _norm_str(tr), "path": ""})
    traits.sort(key=lambda t: (t["type"], t["path"]))
    out: dict[str, Any] = {
        "name": _norm_str(node.get("name")),
        "type": _norm_str(node.get("type")),
        "passing_kind": _norm_str(node.get("passingKind", node.get("passing_kind"))),
        "default": _norm_str(node.get("default")),
        "traits": traits,
    }
    if keep_docs:
        out["description"] = _norm_str(node.get("description"))
    return out


def _norm_arg(node: dict[str, Any], keep_docs: bool = False) -> dict[str, Any]:
    out: dict[str, Any] = {
        "name": _norm_str(node.get("name")),
        "type": _norm_str(node.get("type")),
        "convention": _norm_str(node.get("convention")),
        "passing_kind": _norm_str(node.get("passingKind", node.get("passing_kind"))),
        "default": _norm_str(node.get("default")),
    }
    if keep_docs:
        out["description"] = _norm_str(node.get("description"))
    return out


def _norm_parent_traits(nodes: Any) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for pt in nodes or []:
        if isinstance(pt, dict):
            out.append({
                "name": _norm_str(pt.get("name")),
                "path": _norm_str(pt.get("path")),
                "condition": _norm_str(pt.get("condition")),
            })
        else:
            out.append({"name": _norm_str(pt), "path": "", "condition": ""})
    out.sort(key=lambda p: (p["name"], p["path"], p["condition"]))
    return out


def _norm_meta(node: dict[str, Any]) -> dict[str, Any]:
    return {
        "deprecated": _norm_str(node.get("deprecated")),
        "is_stable": _norm_bool(node.get("isStable", node.get("is_stable"))),
        "is_stability_tracked": _norm_bool(
            node.get("isStabilityTracked", node.get("is_stability_tracked"))
        ),
        "since_version": _norm_str(node.get("sinceVersion", node.get("since_version"))),
    }


def _norm_function_leaf(
    node: dict[str, Any],
    owner: str,
    owner_kind: str,
    keep_docs: bool = False,
) -> dict[str, Any]:
    returns = node.get("returns")
    if isinstance(returns, dict):
        return_type = _norm_str(returns.get("type"))
        return_doc = _norm_str(returns.get("doc"))
    else:
        return_type = _norm_str(node.get("return_type", returns))
        return_doc = ""

    out: dict[str, Any] = {
        "name": _norm_str(node.get("name")),
        "owner": owner,
        "owner_kind": owner_kind,
        "signature": _norm_str(node.get("signature")),
        "parameters": [_norm_param(p, keep_docs) for p in (node.get("parameters") or [])],
        "args": [_norm_arg(a, keep_docs) for a in (node.get("args") or [])],
        "return_type": return_type,
        "raises": _norm_bool(node.get("raises")),
        "is_async": _norm_bool(node.get("async", node.get("is_async"))),
        "is_static": _norm_bool(node.get("isStatic", node.get("is_static"))),
        "is_implicit_conversion": _norm_bool(
            node.get("isImplicitConversion", node.get("is_implicit_conversion"))
        ),
        "has_default_implementation": _norm_bool(
            node.get("hasDefaultImplementation", node.get("has_default_implementation"))
        ),
        "constraints": _norm_str(node.get("constraints")),
    }
    out.update(_norm_meta(node))
    if keep_docs:
        out["summary"] = _norm_str(node.get("summary"))
        out["description"] = _norm_str(node.get("description"))
        out["raises_doc"] = _norm_str(node.get("raisesDoc", node.get("raises_doc")))
        out["return_doc"] = return_doc
    return out


def _overload_sort_key(fn: dict[str, Any]) -> str:
    core = {
        "signature": fn["signature"],
        "parameters": fn["parameters"],
        "args": fn["args"],
        "return_type": fn["return_type"],
        "raises": fn["raises"],
        "is_async": fn["is_async"],
        "is_static": fn["is_static"],
        "constraints": fn["constraints"],
    }
    return json.dumps(core, sort_keys=True, separators=(",", ":"))


def normalize_mojodoc(
    raw: dict[str, Any],
    *,
    source: str = "",
    mojo_version: str = "",
    keep_docs: bool = False,
) -> dict[str, Any]:
    """Flatten a `mojo doc` JSON tree into the canonical v1 golden schema."""
    root = raw.get("decl")
    if not isinstance(root, dict):
        raise ValueError("input JSON does not look like `mojo doc` output (missing 'decl' dict)")

    packages: dict[str, dict[str, Any]] = {}
    modules: dict[str, dict[str, Any]] = {}
    structs: dict[str, dict[str, Any]] = {}
    traits: dict[str, dict[str, Any]] = {}
    functions: dict[str, list[dict[str, Any]]] = {}
    aliases: dict[str, dict[str, Any]] = {}
    fields: dict[str, dict[str, Any]] = {}

    def record_function(node: dict[str, Any], owner: str, owner_kind: str) -> str:
        name = _norm_str(node.get("name"))
        fq = f"{owner}.{name}" if owner else name
        overloads = node.get("overloads")
        bucket = functions.setdefault(fq, [])
        if isinstance(overloads, list) and overloads:
            for ov in overloads:
                bucket.append(_norm_function_leaf(ov, owner, owner_kind, keep_docs))
        else:
            bucket.append(_norm_function_leaf(node, owner, owner_kind, keep_docs))
        return fq

    def record_alias(node: dict[str, Any], owner: str, owner_kind: str) -> str:
        name = _norm_str(node.get("name"))
        fq = f"{owner}.{name}" if owner else name
        entry: dict[str, Any] = {
            "name": name,
            "owner": owner,
            "owner_kind": owner_kind,
            "signature": _norm_str(node.get("signature")),
            "type": _norm_str(node.get("type")),
            "value": _norm_str(node.get("value")),
            "parameters": [_norm_param(p, keep_docs) for p in (node.get("parameters") or [])],
        }
        entry.update(_norm_meta(node))
        if keep_docs:
            entry["summary"] = _norm_str(node.get("summary"))
            entry["description"] = _norm_str(node.get("description"))
        aliases[fq] = entry
        return fq

    def record_fields(
        owner: str, owner_kind: str, field_nodes: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        out_list: list[dict[str, Any]] = []
        for idx, fnode in enumerate(field_nodes or []):
            fname = _norm_str(fnode.get("name"))
            ftype = _norm_str(fnode.get("type"))
            item: dict[str, Any] = {"name": fname, "type": ftype}
            if keep_docs:
                item["summary"] = _norm_str(fnode.get("summary"))
                item["description"] = _norm_str(fnode.get("description"))
            out_list.append(item)
            ffq = f"{owner}.{fname}" if owner else fname
            flat_item: dict[str, Any] = {
                "name": fname,
                "owner": owner,
                "owner_kind": owner_kind,
                "index": idx,
                "type": ftype,
            }
            if keep_docs:
                flat_item["summary"] = item["summary"]
                flat_item["description"] = item["description"]
            fields[ffq] = flat_item
        return out_list

    def walk_type_decl(node: dict[str, Any], mod_fq: str, kind: str) -> str:
        name = _norm_str(node.get("name"))
        fq = f"{mod_fq}.{name}" if mod_fq else name
        field_list = record_fields(fq, kind, node.get("fields") or [])
        fn_refs = sorted({record_function(f, fq, kind) for f in (node.get("functions") or [])})
        alias_refs = sorted({record_alias(a, fq, kind) for a in (node.get("aliases") or [])})

        entry: dict[str, Any] = {
            "name": name,
            "module": mod_fq,
            "parent_traits": _norm_parent_traits(node.get("parentTraits")),
            "fields": field_list,
            "functions": fn_refs,
            "aliases": alias_refs,
        }
        if kind == "struct":
            entry["signature"] = _norm_str(node.get("signature"))
            entry["convention"] = _norm_str(node.get("convention"))
            entry["constraints"] = _norm_str(node.get("constraints"))
            entry["parameters"] = [
                _norm_param(p, keep_docs) for p in (node.get("parameters") or [])
            ]
        entry.update(_norm_meta(node))
        if keep_docs:
            entry["summary"] = _norm_str(node.get("summary"))
            entry["description"] = _norm_str(node.get("description"))

        if kind == "struct":
            structs[fq] = entry
        else:
            traits[fq] = entry
        return fq

    def walk_module(node: dict[str, Any], pkg_fq: str) -> str:
        name = _norm_str(node.get("name"))
        fq = f"{pkg_fq}.{name}" if pkg_fq else name
        struct_refs = sorted(walk_type_decl(s, fq, "struct") for s in (node.get("structs") or []))
        trait_refs = sorted(walk_type_decl(t, fq, "trait") for t in (node.get("traits") or []))
        fn_refs = sorted({record_function(f, fq, "module") for f in (node.get("functions") or [])})
        alias_refs = sorted({record_alias(a, fq, "module") for a in (node.get("aliases") or [])})
        entry: dict[str, Any] = {
            "name": name,
            "package": pkg_fq,
            "structs": struct_refs,
            "traits": trait_refs,
            "functions": fn_refs,
            "aliases": alias_refs,
        }
        if keep_docs:
            entry["summary"] = _norm_str(node.get("summary"))
            entry["description"] = _norm_str(node.get("description"))
        modules[fq] = entry
        return fq

    def walk_package(node: dict[str, Any], parent_fq: str) -> str:
        name = _norm_str(node.get("name"))
        fq = f"{parent_fq}.{name}" if parent_fq else name
        mod_refs = sorted(walk_module(m, fq) for m in (node.get("modules") or []))
        subpkg_refs = sorted(walk_package(p, fq) for p in (node.get("packages") or []))
        entry: dict[str, Any] = {
            "name": name,
            "parent": parent_fq,
            "modules": mod_refs,
            "packages": subpkg_refs,
        }
        if keep_docs:
            entry["summary"] = _norm_str(node.get("summary"))
            entry["description"] = _norm_str(node.get("description"))
        packages[fq] = entry
        return fq

    root_kind = _norm_str(root.get("kind"))
    if root_kind == "module":
        root_name = walk_module(root, "")
    else:
        root_name = walk_package(root, "")

    for fq in list(functions.keys()):
        functions[fq].sort(key=_overload_sort_key)

    total_fns = sum(len(ovs) for ovs in functions.values())
    overloaded_groups = sum(1 for ovs in functions.values() if len(ovs) > 1)
    total_params = (
        sum(len(s.get("parameters") or []) for s in structs.values())
        + sum(len(a.get("parameters") or []) for a in aliases.values())
        + sum(len(ov.get("parameters") or []) for ovs in functions.values() for ov in ovs)
    )
    total_args = sum(len(ov.get("args") or []) for ovs in functions.values() for ov in ovs)

    stats = {
        "packages": len(packages),
        "modules": len(modules),
        "structs": len(structs),
        "traits": len(traits),
        "function_groups": len(functions),
        "overloaded_groups": overloaded_groups,
        "functions": total_fns,
        "aliases": len(aliases),
        "fields": len(fields),
        "parameters": total_params,
        "arguments": total_args,
        "raising_functions": sum(
            1 for ovs in functions.values() for ov in ovs if ov.get("raises")
        ),
        "constrained_functions": sum(
            1 for ovs in functions.values() for ov in ovs if ov.get("constraints")
        ),
        "constrained_structs": sum(1 for s in structs.values() if s.get("constraints")),
        "struct_conformances": sum(len(s.get("parent_traits") or []) for s in structs.values()),
        "conditional_conformances": sum(
            1
            for s in structs.values()
            for pt in (s.get("parent_traits") or [])
            if pt.get("condition")
        ),
        "trait_parents": sum(len(t.get("parent_traits") or []) for t in traits.values()),
        "args_with_default": sum(
            1
            for ovs in functions.values()
            for ov in ovs
            for a in (ov.get("args") or [])
            if a.get("default")
        ),
        "params_with_default": (
            sum(
                1
                for s in structs.values()
                for p in (s.get("parameters") or [])
                if p.get("default")
            )
            + sum(
                1
                for a in aliases.values()
                for p in (a.get("parameters") or [])
                if p.get("default")
            )
            + sum(
                1
                for ovs in functions.values()
                for ov in ovs
                for p in (ov.get("parameters") or [])
                if p.get("default")
            )
        ),
    }

    return {
        "schema_version": SCHEMA_VERSION,
        "generator": "mojodoc_golden.py",
        "mojo_version": mojo_version,
        "doc_version": _norm_str(raw.get("version")),
        "source": source,
        "root_package": root_name,
        "keep_docs": keep_docs,
        "stats": stats,
        "packages": dict(sorted(packages.items())),
        "modules": dict(sorted(modules.items())),
        "structs": dict(sorted(structs.items())),
        "traits": dict(sorted(traits.items())),
        "functions": dict(sorted(functions.items())),
        "aliases": dict(sorted(aliases.items())),
        "fields": dict(sorted(fields.items())),
    }


def load_canonical(path: Path, *, keep_docs: bool = False) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if data.get("schema_version") == SCHEMA_VERSION and "structs" in data and "functions" in data:
        return data
    if "decl" in data:
        return normalize_mojodoc(data, source=str(path), keep_docs=keep_docs)
    raise ValueError(f"unrecognized golden/candidate JSON format in {path}")


def cmd_extract(args: argparse.Namespace) -> int:
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    mojo_ver = ""
    source = ""
    if args.raw_json:
        raw_path = Path(args.raw_json)
        if not raw_path.is_file():
            print(f"error: raw JSON not found: {raw_path}", file=sys.stderr)
            return 1
        source = str(raw_path)
        with raw_path.open("r", encoding="utf-8") as fh:
            raw = json.load(fh)
        mojo_ver = _norm_str(raw.get("version"))
    else:
        mojo_bin, env = resolve_mojo_env(REPO_ROOT)
        mojo_ver = get_mojo_version(mojo_bin, env, REPO_ROOT)
        env_dir = Path(resolve_env_dir(mojo_bin, env))
        target = Path(args.input) if args.input else (env_dir / "lib" / "mojo" / "std.mojoc")
        if not target.exists():
            print(f"error: input path not found: {target}", file=sys.stderr)
            return 1
        source = str(target)

        tmp_ctx = None
        if args.save_raw:
            raw_out = Path(args.save_raw)
            raw_out.parent.mkdir(parents=True, exist_ok=True)
        else:
            tmp_ctx = tempfile.NamedTemporaryFile(
                prefix="mojodoc_raw_", suffix=".json", delete=False
            )
            raw_out = Path(tmp_ctx.name)
            tmp_ctx.close()

        try:
            cmd = [mojo_bin, "doc", "-o", str(raw_out)]
            for inc in args.include or []:
                cmd.extend(["-I", inc])
            if args.namespace:
                cmd.extend(["--namespace", args.namespace])
            if args.disable_builtins:
                cmd.append("--disable-builtins")
            cmd.append(str(target))

            proc = subprocess.run(
                cmd, cwd=REPO_ROOT, env=env, capture_output=True, text=True, check=False
            )
            if proc.returncode != 0:
                if proc.stdout:
                    sys.stdout.write(proc.stdout)
                if proc.stderr:
                    sys.stderr.write(proc.stderr)
                print(f"error: mojo doc failed with exit code {proc.returncode}", file=sys.stderr)
                return proc.returncode or 1

            with raw_out.open("r", encoding="utf-8") as fh:
                raw = json.load(fh)
        finally:
            if tmp_ctx is not None and raw_out.exists():
                raw_out.unlink()

    golden = normalize_mojodoc(
        raw,
        source=source,
        mojo_version=mojo_ver,
        keep_docs=args.keep_docs,
    )
    tmp_out = out_path.with_suffix(out_path.suffix + f".tmp.{os.getpid()}")
    with tmp_out.open("w", encoding="utf-8") as fh:
        json.dump(golden, fh, indent=2, sort_keys=True)
        fh.write("\n")
    os.replace(tmp_out, out_path)

    st = golden["stats"]
    print(
        f"Wrote {out_path} ({out_path.stat().st_size:,} bytes): "
        f"{st['packages']} packages, {st['modules']} modules, "
        f"{st['structs']} structs, {st['traits']} traits, "
        f"{st['functions']} functions ({st['function_groups']} groups, "
        f"{st['overloaded_groups']} overloaded), {st['aliases']} aliases, "
        f"{st['fields']} fields"
    )
    return 0


def _classify_field(field_path: str) -> str:
    if ".parent_traits" in field_path:
        return "conformance_mismatches"
    if ".fields" in field_path:
        return "field_mismatches"
    if ".args" in field_path:
        return "arg_mismatches"
    if ".parameters" in field_path:
        return "param_mismatches"
    if field_path.endswith(".return_type"):
        return "return_type_mismatches"
    if field_path.endswith(".raises"):
        return "raises_mismatches"
    if field_path.endswith(".constraints"):
        return "constraint_mismatches"
    if field_path.endswith(".signature"):
        return "signature_mismatches"
    return "other_mismatches"


def _diff_values(
    a: Any,
    b: Any,
    path: str,
    out: list[dict[str, Any]],
    *,
    ignore_keys: set[str],
    ignore_order: bool,
) -> None:
    if type(a) is not type(b):
        out.append({"path": path, "golden": a, "candidate": b})
        return
    if isinstance(a, dict):
        all_keys = sorted(set(a.keys()) | set(b.keys()))
        for k in all_keys:
            if k in ignore_keys:
                continue
            kp = f"{path}.{k}" if path else k
            if k not in a:
                out.append({"path": kp, "golden": None, "candidate": b[k], "kind": "extra_field"})
            elif k not in b:
                out.append({"path": kp, "golden": a[k], "candidate": None, "kind": "missing_field"})
            else:
                _diff_values(a[k], b[k], kp, out, ignore_keys=ignore_keys, ignore_order=ignore_order)
        return
    if isinstance(a, list):
        if ignore_order and all(isinstance(x, str) for x in a + b):
            if sorted(a) != sorted(b):
                out.append({"path": path, "golden": sorted(a), "candidate": sorted(b)})
            return
        if len(a) != len(b):
            out.append({
                "path": f"{path}.__len__",
                "golden": len(a),
                "candidate": len(b),
            })
        for idx, (xa, xb) in enumerate(zip(a, b)):
            _diff_values(
                xa, xb, f"{path}[{idx}]", out, ignore_keys=ignore_keys, ignore_order=ignore_order
            )
        return
    if a != b:
        out.append({"path": path, "golden": a, "candidate": b})


def _diff_function_group(
    fq: str,
    g_ovs: list[dict[str, Any]],
    c_ovs: list[dict[str, Any]],
    ignore_keys: set[str],
) -> tuple[int, int, int, int, list[dict[str, Any]]]:
    """Compare overloads of a single qualified function name.

    Returns (matched, missing, extra, mismatched, diffs).
    """
    diffs: list[dict[str, Any]] = []
    # 1. Exact canonical match ignoring ignored keys.
    def strip_ignored(d: dict[str, Any]) -> str:
        return json.dumps(
            {k: v for k, v in d.items() if k not in ignore_keys},
            sort_keys=True,
            separators=(",", ":"),
        )

    c_buckets: dict[str, list[dict[str, Any]]] = {}
    for cov in c_ovs:
        c_buckets.setdefault(strip_ignored(cov), []).append(cov)

    unmatched_g: list[dict[str, Any]] = []
    matched = 0
    for gov in g_ovs:
        key = strip_ignored(gov)
        lst = c_buckets.get(key)
        if lst:
            lst.pop()
            matched += 1
        else:
            unmatched_g.append(gov)

    unmatched_c: list[dict[str, Any]] = []
    for lst in c_buckets.values():
        unmatched_c.extend(lst)

    # 2. Pair remaining overloads by signature first, then positionally.
    mismatched = 0
    missing = 0
    extra = 0

    c_by_sig: dict[str, list[dict[str, Any]]] = {}
    for cov in unmatched_c:
        c_by_sig.setdefault(cov.get("signature", ""), []).append(cov)

    still_g: list[dict[str, Any]] = []
    for gov in unmatched_g:
        sig = gov.get("signature", "")
        lst = c_by_sig.get(sig)
        if lst:
            cov = lst.pop(0)
            mismatched += 1
            _diff_values(gov, cov, fq, diffs, ignore_keys=ignore_keys, ignore_order=False)
        else:
            still_g.append(gov)

    still_c: list[dict[str, Any]] = []
    for lst in c_by_sig.values():
        still_c.extend(lst)
    still_g.sort(key=_overload_sort_key)
    still_c.sort(key=_overload_sort_key)

    pair_count = min(len(still_g), len(still_c))
    for i in range(pair_count):
        mismatched += 1
        _diff_values(
            still_g[i],
            still_c[i],
            f"{fq}[overload {i}]",
            diffs,
            ignore_keys=ignore_keys,
            ignore_order=False,
        )

    for gov in still_g[pair_count:]:
        missing += 1
        diffs.append({
            "kind": "missing_decl",
            "category": "functions",
            "name": fq,
            "signature": gov.get("signature", ""),
        })
    for cov in still_c[pair_count:]:
        extra += 1
        diffs.append({
            "kind": "extra_decl",
            "category": "functions",
            "name": fq,
            "signature": cov.get("signature", ""),
        })

    return matched, missing, extra, mismatched, diffs


def cmd_compare(args: argparse.Namespace) -> int:
    golden = load_canonical(Path(args.golden))
    candidate = load_canonical(Path(args.candidate))

    ignore_keys: set[str] = set()
    if args.ignore_docs:
        ignore_keys.update({"summary", "description", "raises_doc", "return_doc"})
    if args.ignore_meta:
        ignore_keys.update({"deprecated", "is_stable", "is_stability_tracked", "since_version"})
    if args.ignore_signature_text:
        ignore_keys.add("signature")

    categories = ("packages", "modules", "structs", "traits", "functions", "aliases", "fields")
    per_cat: dict[str, dict[str, int]] = {}
    mismatch_breakdown: dict[str, int] = {
        "signature_mismatches": 0,
        "field_mismatches": 0,
        "conformance_mismatches": 0,
        "arg_mismatches": 0,
        "param_mismatches": 0,
        "return_type_mismatches": 0,
        "raises_mismatches": 0,
        "constraint_mismatches": 0,
        "alias_mismatches": 0,
        "other_mismatches": 0,
    }
    all_diffs: list[dict[str, Any]] = []
    truncated = 0
    max_diffs = args.max_diffs

    def push_diff(item: dict[str, Any]) -> None:
        nonlocal truncated
        if max_diffs == 0 or len(all_diffs) < max_diffs:
            all_diffs.append(item)
        else:
            truncated += 1

    totals = {"golden": 0, "candidate": 0, "matched": 0, "missing": 0, "extra": 0, "mismatched": 0}

    for cat in categories:
        g_map = golden.get(cat) or {}
        c_map = candidate.get(cat) or {}
        g_keys = set(g_map.keys())
        c_keys = set(c_map.keys())
        stat = {"golden": 0, "candidate": 0, "matched": 0, "missing": 0, "extra": 0, "mismatched": 0}

        if cat == "functions":
            stat["golden"] = sum(len(v) for v in g_map.values())
            stat["candidate"] = sum(len(v) for v in c_map.values())
            for fq in sorted(g_keys - c_keys):
                for ov in g_map[fq]:
                    stat["missing"] += 1
                    push_diff({
                        "kind": "missing_decl",
                        "category": cat,
                        "name": fq,
                        "signature": ov.get("signature", ""),
                    })
            for fq in sorted(c_keys - g_keys):
                for ov in c_map[fq]:
                    stat["extra"] += 1
                    push_diff({
                        "kind": "extra_decl",
                        "category": cat,
                        "name": fq,
                        "signature": ov.get("signature", ""),
                    })
            for fq in sorted(g_keys & c_keys):
                m, miss, ext, mism, dlist = _diff_function_group(
                    fq, g_map[fq], c_map[fq], ignore_keys
                )
                stat["matched"] += m
                stat["missing"] += miss
                stat["extra"] += ext
                stat["mismatched"] += mism
                for d in dlist:
                    if d.get("kind") in ("missing_decl", "extra_decl"):
                        push_diff(d)
                    else:
                        bkey = _classify_field(d.get("path", ""))
                        mismatch_breakdown[bkey] += 1
                        push_diff({
                            "kind": "field_mismatch",
                            "category": cat,
                            "name": fq,
                            "bucket": bkey,
                            **d,
                        })
        else:
            stat["golden"] = len(g_map)
            stat["candidate"] = len(c_map)
            for fq in sorted(g_keys - c_keys):
                stat["missing"] += 1
                push_diff({"kind": "missing_decl", "category": cat, "name": fq})
            for fq in sorted(c_keys - g_keys):
                stat["extra"] += 1
                push_diff({"kind": "extra_decl", "category": cat, "name": fq})
            for fq in sorted(g_keys & c_keys):
                dlist: list[dict[str, Any]] = []
                _diff_values(
                    g_map[fq],
                    c_map[fq],
                    fq,
                    dlist,
                    ignore_keys=ignore_keys,
                    ignore_order=not args.check_order,
                )
                if not dlist:
                    stat["matched"] += 1
                else:
                    stat["mismatched"] += 1
                    for d in dlist:
                        if cat == "aliases":
                            bkey = "alias_mismatches"
                        elif cat == "fields":
                            bkey = "field_mismatches"
                        else:
                            bkey = _classify_field(d.get("path", ""))
                        mismatch_breakdown[bkey] += 1
                        push_diff({
                            "kind": "field_mismatch",
                            "category": cat,
                            "name": fq,
                            "bucket": bkey,
                            **d,
                        })

        per_cat[cat] = stat
        for k in totals:
            totals[k] += stat[k]

    exact_pct = (100.0 * totals["matched"] / totals["golden"]) if totals["golden"] else 100.0
    report = {
        "golden": str(args.golden),
        "candidate": str(args.candidate),
        "totals": totals,
        "exact_match_pct": round(exact_pct, 4),
        "per_category": per_cat,
        "mismatch_breakdown": mismatch_breakdown,
        "diffs_shown": len(all_diffs),
        "diffs_truncated": truncated,
        "diffs": all_diffs,
    }

    if args.json_out:
        jout = Path(args.json_out)
        jout.parent.mkdir(parents=True, exist_ok=True)
        with jout.open("w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, sort_keys=True)
            fh.write("\n")

    print(
        f"Compare golden={args.golden} vs candidate={args.candidate}\n"
        f"  Totals: golden={totals['golden']} candidate={totals['candidate']} "
        f"matched={totals['matched']} missing={totals['missing']} "
        f"extra={totals['extra']} mismatched={totals['mismatched']} "
        f"({exact_pct:.2f}% exact)"
    )
    for cat in categories:
        s = per_cat[cat]
        print(
            f"  {cat:10s}: golden={s['golden']:5d} candidate={s['candidate']:5d} "
            f"matched={s['matched']:5d} missing={s['missing']:5d} "
            f"extra={s['extra']:5d} mismatched={s['mismatched']:5d}"
        )
    nonzero_b = {k: v for k, v in mismatch_breakdown.items() if v}
    if nonzero_b:
        print("  Mismatch breakdown:", ", ".join(f"{k}={v}" for k, v in sorted(nonzero_b.items())))
    if all_diffs:
        print(f"  Sample diffs ({len(all_diffs)} shown, {truncated} truncated):")
        for d in all_diffs:
            kind = d["kind"]
            if kind in ("missing_decl", "extra_decl"):
                sig = f" ({d['signature']})" if d.get("signature") else ""
                print(f"    [{kind}] {d['category']}:{d['name']}{sig}")
            else:
                print(
                    f"    [{kind}] {d['category']}:{d['path']} "
                    f"golden={d.get('golden')!r} candidate={d.get('candidate')!r}"
                )

    has_diff = bool(totals["missing"] or totals["extra"] or totals["mismatched"])
    return 1 if has_diff else 0


def cmd_stats(args: argparse.Namespace) -> int:
    golden_path = Path(args.golden)
    golden = load_canonical(golden_path)
    st = golden.get("stats") or {}

    pkg_counts: dict[str, int] = {}
    for fq in (golden.get("modules") or {}):
        parts = fq.split(".")
        top = parts[1] if len(parts) > 1 else parts[0]
        pkg_counts[top] = pkg_counts.get(top, 0) + 1

    top_pkgs = sorted(pkg_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:10]
    summary = {
        "file": str(golden_path),
        "size_bytes": golden_path.stat().st_size,
        "schema_version": golden.get("schema_version"),
        "mojo_version": golden.get("mojo_version"),
        "doc_version": golden.get("doc_version"),
        "root_package": golden.get("root_package"),
        "stats": st,
        "top_packages_by_modules": top_pkgs,
    }
    if args.json:
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0

    print(f"Golden: {golden_path} ({summary['size_bytes']:,} bytes)")
    print(
        f"  schema_version={summary['schema_version']} "
        f"mojo_version={summary['mojo_version']!r} "
        f"doc_version={summary['doc_version']!r} "
        f"root={summary['root_package']!r}"
    )
    for k in (
        "packages",
        "modules",
        "structs",
        "traits",
        "functions",
        "function_groups",
        "overloaded_groups",
        "aliases",
        "fields",
        "parameters",
        "arguments",
        "raising_functions",
        "constrained_functions",
        "constrained_structs",
        "struct_conformances",
        "conditional_conformances",
        "trait_parents",
        "args_with_default",
        "params_with_default",
    ):
        if k in st:
            print(f"  {k}: {st[k]}")
    if top_pkgs:
        print("  top_packages_by_modules:", ", ".join(f"{k}={v}" for k, v in top_pkgs))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="mojo doc golden extractor and verifier")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ext = sub.add_parser("extract", help="Run `mojo doc` and emit canonical golden JSON")
    p_ext.add_argument(
        "input",
        nargs="?",
        default=None,
        help="Path to .mojoc file or Mojo package directory (default: std.mojoc)",
    )
    p_ext.add_argument(
        "-o",
        "--output",
        default=str(REPO_ROOT / ".cache" / "std_golden.json"),
        help="Output golden JSON path (default: .cache/std_golden.json)",
    )
    p_ext.add_argument("--raw-json", default=None, help="Normalize an existing mojo doc JSON file")
    p_ext.add_argument("--save-raw", default=None, help="Also save the raw mojo doc JSON output")
    p_ext.add_argument("-I", "--include", action="append", help="Extra import path for mojo doc")
    p_ext.add_argument("--namespace", default=None, help="Forwarded to mojo doc --namespace")
    p_ext.add_argument("--disable-builtins", action="store_true")
    p_ext.add_argument("--keep-docs", action="store_true", help="Retain prose docstrings")
    p_ext.set_defaults(func=cmd_extract)

    p_cmp = sub.add_parser("compare", help="Compare candidate JSON against golden JSON")
    p_cmp.add_argument("--golden", required=True, help="Golden canonical (or raw mojo doc) JSON")
    p_cmp.add_argument("--candidate", required=True, help="Candidate canonical (or raw) JSON")
    p_cmp.add_argument("--json-out", default=None, help="Write full comparison report JSON")
    p_cmp.add_argument(
        "--max-diffs",
        type=int,
        default=50,
        help="Maximum diffs to retain/display (0 = unlimited)",
    )
    p_cmp.add_argument("--ignore-docs", action="store_true", default=True)
    p_cmp.add_argument("--include-docs", dest="ignore_docs", action="store_false")
    p_cmp.add_argument("--ignore-meta", action="store_true", help="Ignore stability/deprecated meta")
    p_cmp.add_argument(
        "--ignore-signature-text",
        action="store_true",
        help="Ignore formatted signature string (still checks structured params/args/return)",
    )
    p_cmp.add_argument(
        "--check-order",
        action="store_true",
        help="Require string ref lists (modules/functions/aliases) to match order",
    )
    p_cmp.set_defaults(func=cmd_compare)

    p_st = sub.add_parser("stats", help="Print summary counts for a golden JSON snapshot")
    p_st.add_argument(
        "--golden",
        default=str(REPO_ROOT / ".cache" / "std_golden.json"),
        help="Golden JSON path (default: .cache/std_golden.json)",
    )
    p_st.add_argument("--json", action="store_true", help="Emit JSON summary")
    p_st.set_defaults(func=cmd_stats)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
