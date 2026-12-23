#!/usr/bin/env python3
"""Opaque-box E2E test runner for mo-lsp (`bin/mo-check`).

Python 3.9.6 compatible, bytecode-free, and strictly decoupled from `src/`.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
E2E_DIR = REPO_ROOT / "tests" / "e2e"
INTEGRATION_DIR = REPO_ROOT / "tests" / "integration"
if str(INTEGRATION_DIR) not in sys.path:
    sys.path.insert(0, str(INTEGRATION_DIR))
from synthetic_mojoc import (
    DEFAULT_ENV_CHECKSUM,
    DEFAULT_ENV_MAX_VERSION,
    DEFAULT_ENV_MOJO_VERSION,
    build_mpkg_header,
    build_skewed_strata_mojoc_bytes,
    compress_zstd_payload,
    ensure_cached_precompiled_package,
    read_active_env_mpkg_info as _read_active_env_mpkg_info,
    zstd_raw_frame,
)

BIN_CACHE_DIR = Path("/tmp/mo_check_bin_cache")
E2E_ORACLE_CACHE_PATH = BIN_CACHE_DIR / "e2e_oracle.json"
E2E_ORACLE_CACHE_MAX_ENTRIES = 2000
DEFAULT_JOBS = max(1, min(6, os.cpu_count() or 4))

VALID_TIERS = (1, 2, 3, 4)
VALID_FEATURES = {f"F{i:02d}" for i in range(1, 19)}
VALID_KINDS = {"file", "fixture_copy", "cli", "corrupt_mojoc", "external"}
VALID_ORACLES = {
    "compile_pass",
    "compile_fail",
    "skip_mojo13_divergence",
    "cli_only",
    "corrupt_mojoc",
}
VALID_SEVERITIES = {"error", "warning", "note"}

EXPECTED_CHECKSUM_20261121 = (
    "95ac305171e1ec3a62ee336d005967c1ef71093bdb625d136bdf3acbf8b95fcf"
)
MOTOML_SRC_DIR = Path("/Users/samuel/coding/mojo/motoml/src")

KNOWN_PLACEHOLDERS = (
    "{FIXTURE}",
    "{REPO_ROOT}",
    "{TEMP_DIR}",
    "{EXPECTED_CHECKSUM_20261121}",
    "{ACTIVE_ENV_CHECKSUM}",
    "{ENV_STD_MOJOC_DIR}",
    "{PRECOMPILED_MOTOML_DIR}",
)

_PLACEHOLDER_CACHE_LOCK = threading.Lock()
_ACTIVE_CHECKSUM_CACHE: Dict[str, str] = {}
_PRECOMPILED_MOTOML_DIR_CACHE: Optional[str] = None

# Constructed dynamically so this file never contains literal banned tokens.
_LEGACY_STUB_NAME = "std_" + "stubs"
_LEGACY_PACK_NAME = "std_" + "pack"
_LEGACY_MO_NAME = "mo" + "pack"
_LEGACY_PACK_TOKEN = "MO" + "PACK02"

BANNED_NAME_RE = re.compile(
    r"(?i)(" + _LEGACY_STUB_NAME + r"|" + _LEGACY_PACK_NAME + r"|" + _LEGACY_MO_NAME + r")"
)
BANNED_TOKEN_RE = re.compile(
    r"\b(" + _LEGACY_PACK_TOKEN + r"|" + _LEGACY_STUB_NAME + r")\b"
)
BANNED_SUFFIXES = (".pyc", ".ll", ".o", ".mojoc", ".mojopkg", ".🔥", ".DS_Store")
SCANNED_TEXT_SUFFIXES = (".mojo", ".py", ".json", ".toml", ".sh", ".fixture")
NATIVE_BINARY_MAGICS = (
    b"\x7fELF",
    b"\xfe\xed\xfa\xce",
    b"\xce\xfa\xed\xfe",
    b"\xfe\xed\xfa\xcf",
    b"\xcf\xfa\xed\xfe",
    b"\xca\xfe\xba\xbe",
    b"\xbe\xba\xfe\xca",
)


def is_non_bool_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def is_non_bool_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def has_native_magic(path: Path) -> bool:
    try:
        with path.open("rb") as fh:
            head = fh.read(4)
    except OSError:
        return False
    return any(head.startswith(magic) for magic in NATIVE_BINARY_MAGICS)


def check_e2e_hygiene(e2e_dir: Path) -> List[str]:
    """Verify tests/e2e/ contains no banned tokens, binaries, or temp artifacts."""
    errors: List[str] = []
    if not e2e_dir.exists():
        return errors

    visited: Set[str] = set()
    for root_str, dirnames, filenames in os.walk(e2e_dir, followlinks=True):
        real_root = os.path.realpath(root_str)
        if real_root in visited:
            dirnames[:] = []
            continue
        visited.add(real_root)
        root_path = Path(root_str)

        kept_dirs: List[str] = []
        for dname in sorted(dirnames):
            dpath = root_path / dname
            if dpath.is_symlink() and not dpath.exists():
                errors.append(f"broken symlink in E2E dir: {dpath}")
                continue
            if dname == "__pycache__":
                errors.append(f"forbidden __pycache__ directory in E2E dir: {dpath}")
                continue
            if BANNED_NAME_RE.search(dname):
                errors.append(f"forbidden stub-named directory in E2E dir: {dpath}")
                continue
            kept_dirs.append(dname)
        dirnames[:] = kept_dirs

        for fname in sorted(filenames):
            fpath = root_path / fname
            if fpath.is_symlink() and not fpath.exists():
                errors.append(f"broken symlink in E2E dir: {fpath}")
                continue
            if BANNED_NAME_RE.search(fname):
                errors.append(f"forbidden stub-named file in E2E dir: {fpath}")
            if fname.endswith(BANNED_SUFFIXES):
                errors.append(f"forbidden artifact file in E2E dir: {fpath}")
            if fpath.is_file() and has_native_magic(fpath):
                errors.append(f"forbidden native binary in E2E dir: {fpath}")

            if fname.endswith(SCANNED_TEXT_SUFFIXES) or fname.endswith(".🔥"):
                try:
                    text = fpath.read_text(encoding="utf-8", errors="replace")
                except OSError as exc:
                    errors.append(f"failed to read {fpath} during hygiene scan: {exc}")
                    continue
                for lineno, line in enumerate(text.splitlines(), start=1):
                    match = BANNED_TOKEN_RE.search(line)
                    if match:
                        errors.append(
                            f"forbidden stub token {match.group(1)!r} at {fpath}:{lineno}"
                        )
    return errors


def resolve_mo_check_bin(raw_bin: str) -> Tuple[Optional[Path], Optional[str]]:
    candidate = Path(raw_bin)
    resolved: Optional[Path] = None
    if candidate.is_absolute():
        resolved = candidate
    elif (REPO_ROOT / candidate).exists():
        resolved = REPO_ROOT / candidate
    elif candidate.exists():
        resolved = candidate.resolve()
    else:
        which_path = shutil.which(raw_bin)
        if which_path:
            resolved = Path(which_path)

    if resolved is None or not resolved.exists():
        return None, f"mo-check binary not found: {raw_bin} (checked under {REPO_ROOT})"
    if not resolved.is_file():
        return None, f"mo-check path is not a file: {resolved}"
    if not os.access(resolved, os.X_OK):
        return None, f"mo-check binary is not executable: {resolved}"
    return resolved, None


def resolve_mojo_env() -> Tuple[List[str], Dict[str, str]]:
    """Build command prefix and env with MODULAR_HOME=.pixi/envs/default/share/max."""
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    pixi_env = REPO_ROOT / ".pixi" / "envs" / "default"
    mojo_bin = pixi_env / "bin" / "mojo"
    if mojo_bin.is_file() and os.access(mojo_bin, os.X_OK):
        env["PATH"] = str(pixi_env / "bin") + os.pathsep + env.get("PATH", "")
        env["CONDA_PREFIX"] = str(pixi_env)
        share_max = pixi_env / "share" / "max"
        env["MODULAR_HOME"] = str(share_max if share_max.exists() else pixi_env)
        env.setdefault("MODULAR_TELEMETRY_ENABLED", "0")
        return [str(mojo_bin)], env

    which_mojo = shutil.which("mojo")
    if which_mojo:
        env.setdefault("MODULAR_TELEMETRY_ENABLED", "0")
        return [which_mojo], env

    env.setdefault("MODULAR_TELEMETRY_ENABLED", "0")
    return ["pixi", "run", "mojo"], env


def _parse_version_record(data: bytes, offset: int) -> Optional[Tuple[Tuple[int, int, int, bytes], int]]:
    if offset + 4 >= len(data):
        return None
    major, minor, patch, _ = data[offset : offset + 4]
    nul_pos = data.find(b"\x00", offset + 4)
    if nul_pos == -1:
        return None
    suffix = data[offset + 4 : nul_pos]
    return (major, minor, patch, suffix), nul_pos + 1


def read_active_env_mpkg_info(
    repo_root: Path = REPO_ROOT,
) -> Tuple[Tuple[int, int, int, bytes], Tuple[int, int, int, bytes], bytes]:
    return _read_active_env_mpkg_info(repo_root)


def _get_mojo_version(mojo_cmd: Sequence[str], mojo_env: Dict[str, str], repo_root: Path) -> str:
    proc = subprocess.run(
        list(mojo_cmd) + ["--version"],
        cwd=str(repo_root),
        env=mojo_env,
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.stdout.strip() if proc.returncode == 0 else "unknown"


def _load_e2e_oracle_cache(mojo_ver: str) -> Set[str]:
    if not E2E_ORACLE_CACHE_PATH.is_file():
        return set()
    try:
        data = json.loads(E2E_ORACLE_CACHE_PATH.read_text(encoding="utf-8"))
        if (
            not isinstance(data, dict)
            or data.get("mojo_version") != mojo_ver
            or not isinstance(data.get("passed_keys"), list)
        ):
            return set()
        return {k for k in data["passed_keys"] if isinstance(k, str)}
    except (OSError, json.JSONDecodeError):
        return set()


def _save_e2e_oracle_cache(mojo_ver: str, passed_keys: Sequence[str]) -> None:
    try:
        BIN_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        trimmed = list(passed_keys)[-E2E_ORACLE_CACHE_MAX_ENTRIES:]
        tmp_path = BIN_CACHE_DIR / f".e2e_oracle.json.tmp.{os.getpid()}"
        tmp_path.write_text(
            json.dumps({"mojo_version": mojo_ver, "passed_keys": trimmed}) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp_path, E2E_ORACLE_CACHE_PATH)
    except OSError:
        pass


def _compute_oracle_cache_key(
    target_src: Path, forwarded: Sequence[str], temp_dir: Path
) -> Optional[str]:
    try:
        h = hashlib.sha256()
        h.update(target_src.read_bytes())
        h.update(b"\x00")
        temp_prefix = str(temp_dir.resolve())
        idx = 0
        while idx < len(forwarded):
            flag = forwarded[idx]
            if flag == "-I" and idx + 1 < len(forwarded):
                inc = forwarded[idx + 1]
                inc_path = Path(inc)
                # Normalize temp dir paths while fingerprinting directory contents.
                norm = "<TEMP>" if str(inc_path.resolve()).startswith(temp_prefix) else inc
                h.update(f"-I={norm}\x00".encode("utf-8"))
                if inc_path.is_dir():
                    for root, dirs, files in os.walk(inc_path):
                        dirs[:] = sorted(d for d in dirs if d not in (".git", ".pixi", "__pycache__"))
                        rp = Path(root)
                        for fn in sorted(files):
                            if fn.endswith((".mojo", ".mojoc", ".mojopkg")):
                                fp = rp / fn
                                try:
                                    st = fp.stat()
                                    rel = fp.relative_to(inc_path).as_posix()
                                    h.update(f"{rel}:{st.st_mtime_ns}:{st.st_size}\x00".encode("utf-8"))
                                except OSError:
                                    return None
                idx += 2
                continue
            h.update(f"{flag}\x00".encode("utf-8"))
            idx += 1
        return h.hexdigest()
    except OSError:
        return None


def _safe_relpath(base_dir: Path, rel_str: str) -> Path:
    rel = Path(rel_str)
    if rel.is_absolute():
        raise ValueError(f"relative path required inside temp dir, got: {rel_str!r}")
    dest = (base_dir / rel).resolve()
    base_resolved = base_dir.resolve()
    if dest != base_resolved and base_resolved not in dest.parents:
        raise ValueError(f"path escapes temp dir: {rel_str!r}")
    return dest


def _build_corrupt_mojoc_bytes(
    mode: str,
    spec: Dict[str, Any],
    env_mojo_ver: Tuple[int, int, int, bytes],
    env_max_ver: Tuple[int, int, int, bytes],
    env_checksum: bytes,
) -> bytes:
    aliases = {
        "truncated_header": "truncated",
        "bad_checksum_format": "invalid_checksum_format",
        "checksum_mismatch": "invalid_checksum",
        "bad_mlir_magic": "invalid_mlir_magic",
        "bad_mlir_version": "invalid_mlir_version",
        "truncated_mlir": "mlir_decode_error",
        "invalid_mount_under_package": "invalid_mount",
    }
    norm_mode = aliases.get(mode, mode)
    use_py_fallback = bool(spec.get("force_python_zstd_fallback", False))

    if norm_mode == "bad_magic":
        return (
            build_mpkg_header(
                magic=b"MKPG",
                mojo_ver=env_mojo_ver,
                max_ver=env_max_ver,
                checksum=env_checksum,
                uncompressed_size=64,
            )
            + b"\x00" * 32
        )
    if norm_mode == "truncated":
        nbytes = spec.get("truncate_bytes", 7)
        if not is_non_bool_int(nbytes) or nbytes < 0:
            raise ValueError(f"invalid truncate_bytes: {nbytes!r}")
        return b"MPKG\x02\x2e\x2e\x2e"[:nbytes]
    if norm_mode == "invalid_header_size":
        return b"MPKG\x02\x2e\x2e\x2e" + b"A" * 200
    if norm_mode == "invalid_version":
        return (
            build_mpkg_header(
                mojo_ver=(99, 0, 0, b".dev0"),
                max_ver=(99, 0, 0, b".dev0"),
                checksum=env_checksum,
                uncompressed_size=64,
            )
            + b"\x00" * 32
        )
    if norm_mode == "invalid_checksum":
        return (
            build_mpkg_header(
                mojo_ver=env_mojo_ver,
                max_ver=env_max_ver,
                checksum=b"0" * 64,
                uncompressed_size=64,
            )
            + b"\x00" * 32
        )
    if norm_mode == "invalid_checksum_format":
        return (
            build_mpkg_header(
                mojo_ver=env_mojo_ver,
                max_ver=env_max_ver,
                checksum=b"Z" * 64,
                uncompressed_size=64,
            )
            + b"\x00" * 32
        )
    if norm_mode == "corrupt_zstd":
        return (
            build_mpkg_header(
                mojo_ver=env_mojo_ver,
                max_ver=env_max_ver,
                checksum=env_checksum,
                uncompressed_size=64,
            )
            + b"\x28\xb5\x2f\xfd\xff\xff\xff\xffCORRUPT_ZSTD"
        )
    if norm_mode == "invalid_mlir_magic":
        raw = b"BAD!\x06\x00\x00\x00"
        return build_mpkg_header(
            mojo_ver=env_mojo_ver,
            max_ver=env_max_ver,
            checksum=env_checksum,
            uncompressed_size=len(raw),
        ) + compress_zstd_payload(raw, force_python_fallback=use_py_fallback)
    if norm_mode == "invalid_mlir_version":
        raw = b"ML\xefR\x05\x00\x00\x00"
        return build_mpkg_header(
            mojo_ver=env_mojo_ver,
            max_ver=env_max_ver,
            checksum=env_checksum,
            uncompressed_size=len(raw),
        ) + compress_zstd_payload(raw, force_python_fallback=use_py_fallback)
    if norm_mode == "mlir_decode_error":
        raw = b"ML\xefR\x0d\x00"
        return build_mpkg_header(
            mojo_ver=env_mojo_ver,
            max_ver=env_max_ver,
            checksum=env_checksum,
            uncompressed_size=len(raw),
        ) + compress_zstd_payload(raw, force_python_fallback=use_py_fallback)
    if norm_mode == "skewed_strata":
        pkg_name = str(spec.get("pkg_name", "strata")).encode("utf-8")
        return build_skewed_strata_mojoc_bytes(
            force_python_zstd_fallback=use_py_fallback,
            pkg_name=pkg_name,
        )
    if norm_mode == "invalid_mount":
        inner_mode = str(spec.get("inner_mode", "bad_magic"))
        if inner_mode == "invalid_mount":
            inner_mode = "bad_magic"
        return _build_corrupt_mojoc_bytes(
            inner_mode, spec, env_mojo_ver, env_max_ver, env_checksum
        )
    raise ValueError(f"unsupported corrupt_mojoc mode: {mode!r}")


def materialize_corrupt_mojoc(
    temp_dir: Path, spec: Dict[str, Any], repo_root: Path = REPO_ROOT
) -> Path:
    mode = spec.get("mode")
    if not isinstance(mode, str) or not mode:
        raise ValueError("corrupt_mojoc_spec.mode must be a non-empty string")

    default_rel = "badpkg/sub.mojoc" if mode in ("invalid_mount", "invalid_mount_under_package") else "corrupt.mojoc"
    mojoc_rel = spec.get("mojoc_relpath", default_rel)
    if not isinstance(mojoc_rel, str) or not mojoc_rel:
        raise ValueError("corrupt_mojoc_spec.mojoc_relpath must be a non-empty string")

    extra_files = spec.get("extra_files")
    if extra_files is not None:
        if not isinstance(extra_files, dict):
            raise ValueError("corrupt_mojoc_spec.extra_files must be an object")
        for rel_path, content in extra_files.items():
            if not isinstance(rel_path, str) or not isinstance(content, str):
                raise ValueError("corrupt_mojoc_spec.extra_files entries must map str -> str")
            dest = _safe_relpath(temp_dir, rel_path)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(content, encoding="utf-8")

    env_mojo_ver, env_max_ver, env_checksum = read_active_env_mpkg_info(repo_root)
    payload = _build_corrupt_mojoc_bytes(
        mode, spec, env_mojo_ver, env_max_ver, env_checksum
    )

    mojoc_dest = _safe_relpath(temp_dir, mojoc_rel)
    mojoc_dest.parent.mkdir(parents=True, exist_ok=True)
    mojoc_dest.write_bytes(payload)

    caller_file = spec.get("caller_file")
    if caller_file is not None:
        if not isinstance(caller_file, str) or not caller_file:
            raise ValueError("corrupt_mojoc_spec.caller_file must be a non-empty string")
        return _safe_relpath(temp_dir, caller_file)
    return mojoc_dest


def validate_case_dict(case: Any, idx: int, seen_ids: Set[str], source: Path) -> List[str]:
    errs: List[str] = []
    if not isinstance(case, dict):
        return [f"{source}: cases[{idx}] must be an object"]

    cid = case.get("id")
    if not isinstance(cid, str) or not cid.strip():
        errs.append(f"{source}: cases[{idx}].id must be a non-empty string")
        cid = f"<cases[{idx}]>"
    elif cid in seen_ids:
        errs.append(f"{source}: duplicate case id: {cid!r}")
    else:
        seen_ids.add(cid)

    prefix = f"{source} ({cid})"

    feature = case.get("feature")
    if not isinstance(feature, str) or feature not in VALID_FEATURES:
        errs.append(f"{prefix}: invalid feature {feature!r} (expected F01..F18)")

    features = case.get("features")
    if not isinstance(features, list) or not features or any(
        not isinstance(f, str) or f not in VALID_FEATURES for f in features
    ):
        errs.append(f"{prefix}: features must be a non-empty list of F01..F18")
    elif isinstance(feature, str) and feature in VALID_FEATURES and feature not in features:
        errs.append(f"{prefix}: primary feature {feature!r} must be included in features")

    proj_feats = case.get("project_features")
    if not isinstance(proj_feats, list) or not proj_feats or any(
        not is_non_bool_int(pf) or pf < 1 or pf > 22 for pf in proj_feats
    ):
        errs.append(f"{prefix}: project_features must be non-empty list of ints in 1..22")

    for req_str in ("description", "spec_ref"):
        val = case.get(req_str)
        if not isinstance(val, str) or not val.strip():
            errs.append(f"{prefix}: {req_str} must be a non-empty string")

    kind = case.get("kind")
    if not isinstance(kind, str) or kind not in VALID_KINDS:
        errs.append(f"{prefix}: invalid kind {kind!r}")

    fixture = case.get("fixture")
    if kind in ("file", "fixture_copy"):
        if not isinstance(fixture, str) or not fixture.strip():
            errs.append(f"{prefix}: fixture must be a non-empty string for kind={kind!r}")
    elif fixture is not None and not isinstance(fixture, str):
        errs.append(f"{prefix}: fixture must be string or null")

    args = case.get("args")
    if not isinstance(args, list) or any(not isinstance(a, str) for a in args):
        errs.append(f"{prefix}: args must be a list of strings")

    expect_exit = case.get("expect_exit")
    if not is_non_bool_int(expect_exit) or expect_exit not in (0, 1, 2):
        errs.append(f"{prefix}: expect_exit must be 0, 1, or 2")

    check_human = case.get("check_human")
    check_json = case.get("check_json")
    if not isinstance(check_human, bool) or not isinstance(check_json, bool):
        errs.append(f"{prefix}: check_human and check_json must be booleans")
    elif not check_human and not check_json:
        errs.append(f"{prefix}: at least one of check_human or check_json must be true")

    if expect_exit == 2 and check_json is True:
        errs.append(f"{prefix}: expect_exit == 2 must have check_json == false (empty stdout)")

    for int_field in ("expect_errors_min", "expect_warnings_min"):
        val = case.get(int_field)
        if not is_non_bool_int(val) or val < 0:
            errs.append(f"{prefix}: {int_field} must be a non-negative integer")

    exact_err = case.get("expect_errors_exact")
    if exact_err is not None and (not is_non_bool_int(exact_err) or exact_err < 0):
        errs.append(f"{prefix}: expect_errors_exact must be null or non-negative integer")

    max_err = case.get("max_errors")
    if max_err is not None and (not is_non_bool_int(max_err) or max_err < 0):
        errs.append(f"{prefix}: max_errors must be null or non-negative integer")
    elif (
        max_err is not None
        and is_non_bool_int(case.get("expect_errors_min"))
        and max_err < case["expect_errors_min"]
    ):
        errs.append(
            f"{prefix}: max_errors ({max_err}) < expect_errors_min ({case['expect_errors_min']})"
        )

    expected_targets = case.get("expected_targets")
    if expected_targets is not None and (
        not is_non_bool_int(expected_targets) or expected_targets < 1
    ):
        errs.append(f"{prefix}: expected_targets must be null or positive integer")
    elif expected_targets is not None and check_human is False:
        errs.append(f"{prefix}: expected_targets must be null when check_human is false")

    for str_list_field in ("expect_codes", "forbid_codes", "expect_substrings"):
        val = case.get(str_list_field)
        if not isinstance(val, list) or any(not isinstance(x, str) for x in val):
            errs.append(f"{prefix}: {str_list_field} must be a list of strings")

    custom_else = case.get("expect_custom_else")
    if custom_else is not None and not isinstance(custom_else, str):
        errs.append(f"{prefix}: expect_custom_else must be null or string")

    max_ms = case.get("max_duration_ms")
    if max_ms is not None and (not is_non_bool_number(max_ms) or max_ms <= 0):
        errs.append(f"{prefix}: max_duration_ms must be null or > 0 number")

    oracle = case.get("mojo_oracle")
    if not isinstance(oracle, str) or oracle not in VALID_ORACLES:
        errs.append(f"{prefix}: invalid mojo_oracle {oracle!r}")

    corrupt_spec = case.get("corrupt_mojoc_spec")
    if kind == "corrupt_mojoc":
        if not isinstance(corrupt_spec, dict):
            errs.append(f"{prefix}: corrupt_mojoc_spec must be an object for kind='corrupt_mojoc'")
    elif corrupt_spec is not None:
        if kind not in ("file", "fixture_copy", "external") or not isinstance(
            corrupt_spec, dict
        ):
            errs.append(
                f"{prefix}: corrupt_mojoc_spec must be null or an object for kind in "
                f"('file', 'fixture_copy', 'external', 'corrupt_mojoc')"
            )

    extra_env = case.get("env")
    if extra_env is not None:
        if not isinstance(extra_env, dict) or any(
            not isinstance(k, str) or not isinstance(v, str)
            for k, v in extra_env.items()
        ):
            errs.append(f"{prefix}: env must be null or dict[str, str]")

    if check_json is False:
        if exact_err is not None:
            errs.append(f"{prefix}: expect_errors_exact must be null when check_json is false")
        if max_err is not None:
            errs.append(f"{prefix}: max_errors must be null when check_json is false")
        if case.get("expect_errors_min") != 0:
            errs.append(f"{prefix}: expect_errors_min must be 0 when check_json is false")
        if case.get("expect_warnings_min") != 0:
            errs.append(f"{prefix}: expect_warnings_min must be 0 when check_json is false")
        if case.get("expect_codes"):
            errs.append(f"{prefix}: expect_codes must be [] when check_json is false")
        if case.get("forbid_codes"):
            errs.append(f"{prefix}: forbid_codes must be [] when check_json is false")
        if custom_else is not None:
            errs.append(f"{prefix}: expect_custom_else must be null when check_json is false")

    return errs


def load_and_validate_manifest(
    manifest_path: Path, expected_tier: int, seen_ids: Set[str]
) -> Tuple[Optional[Dict[str, Any]], List[str]]:
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return None, [f"{manifest_path}: failed to load JSON: {exc}"]

    errs: List[str] = []
    if not isinstance(data, dict):
        return None, [f"{manifest_path}: top-level JSON must be an object"]
    if not is_non_bool_int(data.get("schema_version")) or data.get("schema_version") != 1:
        errs.append(f"{manifest_path}: schema_version must be integer 1")
    if not is_non_bool_int(data.get("tier")) or data.get("tier") != expected_tier:
        errs.append(f"{manifest_path}: tier must be integer {expected_tier}")
    name = data.get("name")
    if not isinstance(name, str) or not name.strip():
        errs.append(f"{manifest_path}: name must be a non-empty string")
    cases = data.get("cases")
    if not isinstance(cases, list):
        errs.append(f"{manifest_path}: cases must be a list")
    else:
        for idx, case in enumerate(cases):
            errs.extend(validate_case_dict(case, idx, seen_ids, manifest_path))
    return data, errs


def _resolve_fixture_source(e2e_root: Path, raw_fixture: str, repo_root: Path) -> Path:
    p = Path(raw_fixture)
    if p.is_absolute():
        return p
    if raw_fixture.startswith("tests/e2e/") and (repo_root / p).exists():
        return repo_root / p
    return e2e_root / p


def _copy_fixture_to_temp(src: Path, temp_dir: Path) -> Path:
    if src.is_file():
        dest_name = src.name[:-len(".fixture")] if src.name.endswith(".fixture") else src.name
        dest = temp_dir / dest_name
        shutil.copy2(src, dest)
        return dest

    dest_dir = temp_dir / src.name
    dest_dir.mkdir(parents=True, exist_ok=True)
    for root_str, dirnames, filenames in os.walk(src):
        dirnames[:] = [d for d in dirnames if d != "__pycache__"]
        rel_dir = Path(root_str).relative_to(src)
        out_dir = dest_dir / rel_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        for fname in filenames:
            if fname.endswith((".pyc", ".ll", ".o", ".mojoc", ".mojopkg")):
                continue
            src_file = Path(root_str) / fname
            out_name = fname[:-len(".fixture")] if fname.endswith(".fixture") else fname
            shutil.copy2(src_file, out_dir / out_name)
    return dest_dir


def _get_active_env_checksum(repo_root: Path) -> str:
    key = str(repo_root.resolve())
    with _PLACEHOLDER_CACHE_LOCK:
        cached = _ACTIVE_CHECKSUM_CACHE.get(key)
        if cached is not None:
            return cached
    _, _, checksum_bytes = read_active_env_mpkg_info(repo_root)
    val = checksum_bytes.decode("ascii")
    with _PLACEHOLDER_CACHE_LOCK:
        _ACTIVE_CHECKSUM_CACHE[key] = val
    return val


def _get_precompiled_motoml_dir() -> str:
    global _PRECOMPILED_MOTOML_DIR_CACHE
    with _PLACEHOLDER_CACHE_LOCK:
        if _PRECOMPILED_MOTOML_DIR_CACHE is not None:
            return _PRECOMPILED_MOTOML_DIR_CACHE
    mojo_cmd, mojo_env = resolve_mojo_env()
    pkg_dir = ensure_cached_precompiled_package(
        "motoml",
        MOTOML_SRC_DIR,
        mojo_cmd,
        mojo_env,
        cache_root=BIN_CACHE_DIR,
    )
    val = str(pkg_dir)
    with _PLACEHOLDER_CACHE_LOCK:
        _PRECOMPILED_MOTOML_DIR_CACHE = val
    return val


def expand_placeholders(
    raw_items: Sequence[str],
    fixture_path: Optional[Path],
    temp_dir: Path,
    repo_root: Path,
) -> List[str]:
    replacements: Dict[str, str] = {
        "{REPO_ROOT}": str(repo_root),
        "{TEMP_DIR}": str(temp_dir),
        "{EXPECTED_CHECKSUM_20261121}": EXPECTED_CHECKSUM_20261121,
        "{ENV_STD_MOJOC_DIR}": str(repo_root / ".pixi" / "envs" / "default" / "lib" / "mojo"),
    }
    if any("{ACTIVE_ENV_CHECKSUM}" in item for item in raw_items):
        replacements["{ACTIVE_ENV_CHECKSUM}"] = _get_active_env_checksum(repo_root)
    if any("{PRECOMPILED_MOTOML_DIR}" in item for item in raw_items):
        replacements["{PRECOMPILED_MOTOML_DIR}"] = _get_precompiled_motoml_dir()
    if fixture_path is not None:
        replacements["{FIXTURE}"] = str(fixture_path)

    expanded: List[str] = []
    for item in raw_items:
        if "{FIXTURE}" in item and fixture_path is None:
            raise ValueError("args references {FIXTURE} but no fixture was materialized")
        val = item
        for key, target in replacements.items():
            val = val.replace(key, target)
        for token in KNOWN_PLACEHOLDERS:
            if token in val:
                raise ValueError(f"unexpanded placeholder {token} in argument {val!r}")
        expanded.append(val)
    return expanded


def build_human_args(expanded_args: Sequence[str], check_json: bool) -> List[str]:
    if not check_json:
        return list(expanded_args)
    out: List[str] = []
    idx = 0
    while idx < len(expanded_args):
        arg = expanded_args[idx]
        if arg == "--output-format":
            idx += 2
            continue
        if arg.startswith("--output-format="):
            idx += 1
            continue
        out.append(arg)
        idx += 1
    return out


def build_json_args(expanded_args: Sequence[str]) -> List[str]:
    out: List[str] = []
    has_fmt = False
    idx = 0
    while idx < len(expanded_args):
        arg = expanded_args[idx]
        if arg == "--output-format":
            has_fmt = True
            out.append("--output-format")
            if idx + 1 < len(expanded_args):
                out.append("json")
                idx += 2
            else:
                idx += 1
            continue
        if arg.startswith("--output-format="):
            has_fmt = True
            out.append("--output-format=json")
            idx += 1
            continue
        out.append(arg)
        idx += 1

    if not has_fmt:
        if "--" in out:
            dash_idx = out.index("--")
            return out[:dash_idx] + ["--output-format", "json"] + out[dash_idx:]
        return ["--output-format", "json"] + out
    return out


def _validate_span(span: Any, label: str, errors: List[str]) -> None:
    if not isinstance(span, dict):
        errors.append(f"{label} must be an object")
        return
    if not isinstance(span.get("file"), str):
        errors.append(f"{label}.file must be a string")
    sb = span.get("start_byte")
    eb = span.get("end_byte")
    if not is_non_bool_int(sb) or sb < 0:
        errors.append(f"{label}.start_byte must be a non-negative integer")
    if not is_non_bool_int(eb) or eb < 0:
        errors.append(f"{label}.end_byte must be a non-negative integer")
    elif is_non_bool_int(sb) and eb < sb:
        errors.append(f"{label}.end_byte ({eb}) < start_byte ({sb})")
    for coord in ("line", "col"):
        val = span.get(coord)
        if not is_non_bool_int(val) or val < 0:
            errors.append(f"{label}.{coord} must be a non-negative integer")


def validate_json_schema_v1(
    raw_stdout: str, expect_exit: int
) -> Tuple[Optional[Dict[str, Any]], List[str]]:
    errors: List[str] = []
    try:
        data = json.loads(raw_stdout)
    except json.JSONDecodeError as exc:
        return None, [f"invalid JSON on stdout: {exc} (raw={raw_stdout[:200]!r})"]

    if not isinstance(data, dict):
        return None, ["JSON root must be an object"]

    if not is_non_bool_int(data.get("schema_version")) or data.get("schema_version") != 1:
        errors.append(f"schema_version must be integer 1, got {data.get('schema_version')!r}")
    if data.get("tool") != "mo-check":
        errors.append(f"tool must be 'mo-check', got {data.get('tool')!r}")
    if not is_non_bool_int(data.get("exit_code")) or data.get("exit_code") != expect_exit:
        errors.append(f"exit_code must equal {expect_exit}, got {data.get('exit_code')!r}")

    summary = data.get("summary")
    if not isinstance(summary, dict):
        errors.append("summary must be an object")
    else:
        for key in ("errors", "warnings"):
            val = summary.get(key)
            if not is_non_bool_int(val) or val < 0:
                errors.append(f"summary.{key} must be a non-negative integer, got {val!r}")

    diags = data.get("diagnostics")
    if not isinstance(diags, list):
        errors.append("diagnostics must be a list")
    else:
        for idx, diag in enumerate(diags):
            dlabel = f"diagnostics[{idx}]"
            if not isinstance(diag, dict):
                errors.append(f"{dlabel} must be an object")
                continue
            did = diag.get("id")
            if not is_non_bool_int(did) or did < 0:
                errors.append(f"{dlabel}.id must be a non-negative integer")
            sev = diag.get("severity")
            if sev not in VALID_SEVERITIES:
                errors.append(f"{dlabel}.severity invalid: {sev!r}")
            code = diag.get("code")
            if not isinstance(code, str) or not code:
                errors.append(f"{dlabel}.code must be a non-empty string")
            msg = diag.get("message")
            if not isinstance(msg, str) or not msg:
                errors.append(f"{dlabel}.message must be a non-empty string")
            if "custom_else_message" not in diag:
                errors.append(f"{dlabel}.custom_else_message key missing")
            else:
                cem = diag.get("custom_else_message")
                if cem is not None and not isinstance(cem, str):
                    errors.append(f"{dlabel}.custom_else_message must be null or string")
            _validate_span(diag.get("span"), f"{dlabel}.span", errors)

            notes = diag.get("notes")
            if not isinstance(notes, list):
                errors.append(f"{dlabel}.notes must be a list")
            else:
                for nidx, note in enumerate(notes):
                    nlabel = f"{dlabel}.notes[{nidx}]"
                    if not isinstance(note, dict):
                        errors.append(f"{nlabel} must be an object")
                        continue
                    if not isinstance(note.get("message"), str):
                        errors.append(f"{nlabel}.message must be a string")
                    _validate_span(note.get("span"), f"{nlabel}.span", errors)

    if isinstance(summary, dict) and isinstance(diags, list):
        dict_diags = [d for d in diags if isinstance(d, dict)]
        if len(dict_diags) == len(diags):
            diag_err_cnt = sum(1 for d in dict_diags if d.get("severity") == "error")
            diag_warn_cnt = sum(1 for d in dict_diags if d.get("severity") == "warning")
            if is_non_bool_int(summary.get("errors")) and summary["errors"] != diag_err_cnt:
                errors.append(
                    f"summary.errors ({summary['errors']}) != diagnostic error count ({diag_err_cnt})"
                )
            if is_non_bool_int(summary.get("warnings")) and summary["warnings"] != diag_warn_cnt:
                errors.append(
                    f"summary.warnings ({summary['warnings']}) != diagnostic warning count ({diag_warn_cnt})"
                )

    return data, errors


def _extract_mojo_oracle_flags(expanded_args: Sequence[str]) -> List[str]:
    forwarded: List[str] = []
    idx = 0
    while idx < len(expanded_args):
        arg = expanded_args[idx]
        if arg == "--":
            break
        if arg in ("-I", "-D"):
            if idx + 1 < len(expanded_args):
                forwarded.extend([arg, expanded_args[idx + 1]])
                idx += 2
                continue
        elif (arg.startswith("-I") and len(arg) > 2) or (arg.startswith("-D") and len(arg) > 2):
            forwarded.append(arg)
        idx += 1
    return forwarded


def run_mojo_oracle(
    case: Dict[str, Any],
    fixture_path: Optional[Path],
    expanded_args: Sequence[str],
    temp_dir: Path,
    mojo_cmd: Sequence[str],
    mojo_env: Dict[str, str],
    repo_root: Path,
    oracle_sem: Optional[threading.Semaphore] = None,
    oracle_cache: Optional[Set[str]] = None,
    oracle_cache_lock: Optional[threading.Lock] = None,
    oracle_cache_dirty: Optional[List[bool]] = None,
) -> Tuple[str, Optional[str]]:
    if case["mojo_oracle"] != "compile_pass":
        return "skipped", None
    if fixture_path is None:
        return "failed", "--validate-mojo: compile_pass case has no fixture path"

    target_src = fixture_path
    if target_src.is_dir():
        init_file = target_src / "__init__.mojo"
        if init_file.is_file():
            target_src = init_file
        else:
            return "failed", f"--validate-mojo: directory fixture lacks __init__.mojo: {target_src}"

    forwarded = _extract_mojo_oracle_flags(expanded_args)
    cache_key: Optional[str] = None
    if oracle_cache is not None:
        cache_key = _compute_oracle_cache_key(target_src, forwarded, temp_dir)
        if cache_key is not None:
            if oracle_cache_lock is not None:
                with oracle_cache_lock:
                    if cache_key in oracle_cache:
                        return "passed", None
            elif cache_key in oracle_cache:
                return "passed", None

    ll_out = temp_dir / "oracle.ll"
    cmd = list(mojo_cmd) + ["build", "--emit", "llvm"] + forwarded + [str(target_src), "-o", str(ll_out)]
    if oracle_sem is not None:
        with oracle_sem:
            proc = subprocess.run(
                cmd,
                cwd=str(repo_root),
                env=mojo_env,
                capture_output=True,
                text=True,
                check=False,
            )
    else:
        proc = subprocess.run(
            cmd,
            cwd=str(repo_root),
            env=mojo_env,
            capture_output=True,
            text=True,
            check=False,
        )
    if proc.returncode != 0:
        return (
            "failed",
            f"--validate-mojo failed (exit {proc.returncode}) on {target_src}: {proc.stderr.strip() or proc.stdout.strip()}",
        )
    if not ll_out.is_file() or ll_out.stat().st_size == 0:
        return "failed", f"--validate-mojo did not produce non-empty .ll output for {target_src}"

    if cache_key is not None and oracle_cache is not None:
        if oracle_cache_lock is not None:
            with oracle_cache_lock:
                oracle_cache.add(cache_key)
                if oracle_cache_dirty is not None:
                    oracle_cache_dirty[0] = True
        else:
            oracle_cache.add(cache_key)
            if oracle_cache_dirty is not None:
                oracle_cache_dirty[0] = True
    return "passed", None


def run_single_case(
    case: Dict[str, Any],
    e2e_root: Path,
    mo_check_bin: Path,
    validate_mojo: bool,
    mojo_cmd: Optional[Sequence[str]],
    mojo_env: Optional[Dict[str, str]],
    repo_root: Path,
    base_extra_env: Optional[Dict[str, str]] = None,
    oracle_sem: Optional[threading.Semaphore] = None,
    oracle_cache: Optional[Set[str]] = None,
    oracle_cache_lock: Optional[threading.Lock] = None,
    oracle_cache_dirty: Optional[List[bool]] = None,
) -> Dict[str, Any]:
    cid = case["id"]
    failures: List[str] = []
    durations_ms: List[float] = []
    oracle_status = "not_run"

    with tempfile.TemporaryDirectory(prefix="mo_e2e_") as tmp_str:
        temp_dir = Path(tmp_str)
        fixture_path: Optional[Path] = None

        try:
            kind = case["kind"]
            raw_fixture = case.get("fixture")
            if kind == "file":
                fixture_path = _resolve_fixture_source(e2e_root, str(raw_fixture), repo_root)
                if not fixture_path.exists():
                    raise FileNotFoundError(f"fixture not found: {fixture_path}")
            elif kind == "fixture_copy":
                src = _resolve_fixture_source(e2e_root, str(raw_fixture), repo_root)
                if not src.exists():
                    raise FileNotFoundError(f"fixture_copy source not found: {src}")
                fixture_path = _copy_fixture_to_temp(src, temp_dir)
            elif kind == "external":
                if raw_fixture is not None:
                    fixture_path = _resolve_fixture_source(e2e_root, raw_fixture, repo_root)
                    if not fixture_path.exists():
                        raise FileNotFoundError(f"external path not found: {fixture_path}")
            elif kind == "cli":
                if raw_fixture is not None:
                    fixture_path = _resolve_fixture_source(e2e_root, raw_fixture, repo_root)
            elif kind == "corrupt_mojoc":
                fixture_path = materialize_corrupt_mojoc(
                    temp_dir, case["corrupt_mojoc_spec"], repo_root=repo_root
                )

            if kind != "corrupt_mojoc" and case.get("corrupt_mojoc_spec") is not None:
                materialize_corrupt_mojoc(
                    temp_dir, case["corrupt_mojoc_spec"], repo_root=repo_root
                )

            expanded_args = expand_placeholders(case["args"], fixture_path, temp_dir, repo_root)
        except Exception as exc:
            return {
                "id": cid,
                "passed": False,
                "failures": [f"setup failed: {exc}"],
                "durations_ms": durations_ms,
                "oracle": oracle_status,
            }

        sub_env = os.environ.copy()
        sub_env["PYTHONDONTWRITEBYTECODE"] = "1"
        if base_extra_env:
            sub_env.update(base_extra_env)
        if case.get("env"):
            try:
                for k, v in case["env"].items():
                    sub_env[k] = expand_placeholders([v], fixture_path, temp_dir, repo_root)[0]
            except Exception as exc:
                return {
                    "id": cid,
                    "passed": False,
                    "failures": [f"env expansion failed: {exc}"],
                    "durations_ms": durations_ms,
                    "oracle": oracle_status,
                }

        expect_exit = case["expect_exit"]
        max_ms = case["max_duration_ms"]
        human_combined_output: Optional[str] = None
        json_combined_output: Optional[str] = None

        if case["check_human"]:
            human_args = build_human_args(expanded_args, case["check_json"])
            t0 = time.monotonic()
            proc = subprocess.run(
                [str(mo_check_bin)] + human_args,
                cwd=str(repo_root),
                env=sub_env,
                capture_output=True,
                text=True,
                check=False,
            )
            elapsed_ms = (time.monotonic() - t0) * 1000.0
            durations_ms.append(round(elapsed_ms, 2))
            human_combined_output = proc.stdout + "\n" + proc.stderr

            if proc.returncode != expect_exit:
                failures.append(
                    f"[human] expected exit {expect_exit}, got {proc.returncode}; "
                    f"stderr={proc.stderr.strip()!r}"
                )
            if max_ms is not None and elapsed_ms > float(max_ms):
                failures.append(
                    f"[human] duration {elapsed_ms:.1f}ms exceeded max_duration_ms {max_ms}ms"
                )
            if expect_exit == 2 and not case["check_json"] and proc.stdout.strip() != "":
                failures.append(
                    f"[human] exit 2 must leave stdout empty, got {proc.stdout!r}"
                )
            exp_targets = case.get("expected_targets")
            if exp_targets is not None:
                m_targets = re.search(r"Checked\s+(\d+)\s+target\(s\):", proc.stdout)
                if m_targets is None:
                    failures.append(
                        f"[human] missing 'Checked N target(s):' summary line for expected_targets={exp_targets}"
                    )
                else:
                    got_targets = int(m_targets.group(1))
                    if got_targets != exp_targets:
                        failures.append(
                            f"[human] Checked {got_targets} target(s) != expected_targets={exp_targets}"
                        )

        if case["check_json"]:
            json_args = build_json_args(expanded_args)
            t0 = time.monotonic()
            proc = subprocess.run(
                [str(mo_check_bin)] + json_args,
                cwd=str(repo_root),
                env=sub_env,
                capture_output=True,
                text=True,
                check=False,
            )
            elapsed_ms = (time.monotonic() - t0) * 1000.0
            durations_ms.append(round(elapsed_ms, 2))
            json_combined_output = proc.stdout + "\n" + proc.stderr

            if proc.returncode != expect_exit:
                failures.append(
                    f"[json] expected exit {expect_exit}, got {proc.returncode}; "
                    f"stderr={proc.stderr.strip()!r}"
                )
            if max_ms is not None and elapsed_ms > float(max_ms):
                failures.append(
                    f"[json] duration {elapsed_ms:.1f}ms exceeded max_duration_ms {max_ms}ms"
                )

            data, schema_errs = validate_json_schema_v1(proc.stdout, expect_exit)
            failures.extend(f"[json schema] {err}" for err in schema_errs)

            if data is not None and isinstance(data.get("summary"), dict) and isinstance(
                data.get("diagnostics"), list
            ):
                summary = data["summary"]
                err_cnt = summary.get("errors")
                warn_cnt = summary.get("warnings")
                if is_non_bool_int(err_cnt):
                    if err_cnt < case["expect_errors_min"]:
                        failures.append(
                            f"[json] summary.errors={err_cnt} < expect_errors_min={case['expect_errors_min']}"
                        )
                    if (
                        case["expect_errors_exact"] is not None
                        and err_cnt != case["expect_errors_exact"]
                    ):
                        failures.append(
                            f"[json] summary.errors={err_cnt} != expect_errors_exact={case['expect_errors_exact']}"
                        )
                    max_errors = case.get("max_errors")
                    if max_errors is not None and err_cnt > max_errors:
                        failures.append(
                            f"[json] summary.errors={err_cnt} > max_errors={max_errors}"
                        )
                if is_non_bool_int(warn_cnt):
                    if warn_cnt < case["expect_warnings_min"]:
                        failures.append(
                            f"[json] summary.warnings={warn_cnt} < expect_warnings_min={case['expect_warnings_min']}"
                        )

                found_codes = {
                    d.get("code")
                    for d in data["diagnostics"]
                    if isinstance(d, dict) and isinstance(d.get("code"), str)
                }
                for req_code in case["expect_codes"]:
                    if req_code not in found_codes:
                        failures.append(
                            f"[json] missing expected code {req_code!r} (found={sorted(found_codes)})"
                        )
                for bad_code in case["forbid_codes"]:
                    if bad_code in found_codes:
                        failures.append(
                            f"[json] forbidden cascade/unexpected code {bad_code!r} emitted"
                        )
                if case["expect_custom_else"] is not None:
                    needle = case["expect_custom_else"]
                    matched_else = any(
                        isinstance(d, dict)
                        and isinstance(d.get("custom_else_message"), str)
                        and needle in d["custom_else_message"]
                        for d in data["diagnostics"]
                    )
                    if not matched_else:
                        failures.append(
                            f"[json] missing custom_else_message containing {needle!r}"
                        )

        target_text = (
            human_combined_output
            if human_combined_output is not None
            else (json_combined_output or "")
        )
        for sub in case["expect_substrings"]:
            if sub not in target_text:
                failures.append(f"missing expected substring {sub!r} in output")

        if validate_mojo:
            assert mojo_cmd is not None and mojo_env is not None
            oracle_status, oracle_err = run_mojo_oracle(
                case,
                fixture_path,
                expanded_args,
                temp_dir,
                mojo_cmd,
                mojo_env,
                repo_root,
                oracle_sem=oracle_sem,
                oracle_cache=oracle_cache,
                oracle_cache_lock=oracle_cache_lock,
                oracle_cache_dirty=oracle_cache_dirty,
            )
            if oracle_err is not None:
                failures.append(oracle_err)

    return {
        "id": cid,
        "passed": len(failures) == 0,
        "failures": failures,
        "durations_ms": durations_ms,
        "oracle": oracle_status,
    }


def _write_summary_json(path_str: Optional[str], summary: Dict[str, Any]) -> None:
    if not path_str:
        return
    out_path = Path(path_str)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def run_suite(
    e2e_root: Path,
    mo_check_bin: Path,
    selected_tiers: Sequence[int],
    selected_features: Optional[Set[str]],
    quiet: bool,
    validate_mojo: bool,
    summary_json: Optional[str],
    repo_root: Path = REPO_ROOT,
    extra_env: Optional[Dict[str, str]] = None,
    hygiene_dir: Optional[Path] = None,
    emit_output: bool = True,
    jobs: int = DEFAULT_JOBS,
    use_oracle_cache: bool = True,
    selected_ids: Optional[Set[str]] = None,
) -> int:
    summary: Dict[str, Any] = {
        "schema_version": 1,
        "e2e_root": str(e2e_root),
        "mo_check": str(mo_check_bin),
        "tiers": {},
        "totals": {"selected": 0, "passed": 0, "failed": 0},
        "oracle": {"enabled": validate_mojo, "passed": 0, "failed": 0, "skipped": 0},
        "failures": [],
    }

    scan_dir = hygiene_dir if hygiene_dir is not None else e2e_root
    hygiene_errs = check_e2e_hygiene(scan_dir)
    if hygiene_errs:
        for err in hygiene_errs:
            if emit_output:
                print(f"HYGIENE ERROR: {err}", file=sys.stderr)
            summary["failures"].append({"id": "__hygiene__", "failures": [err]})
        _write_summary_json(summary_json, summary)
        return 1

    seen_ids: Set[str] = set()
    manifests: List[Tuple[int, Dict[str, Any]]] = []
    for tier in selected_tiers:
        manifest_path = e2e_root / f"tier{tier}" / "manifest.json"
        if not manifest_path.is_file():
            msg = f"ERROR: missing manifest for tier {tier}: {manifest_path}"
            if emit_output:
                print(msg, file=sys.stderr)
            summary["failures"].append({"id": f"tier{tier}", "failures": [msg]})
            _write_summary_json(summary_json, summary)
            return 1
        data, verrs = load_and_validate_manifest(manifest_path, tier, seen_ids)
        if verrs or data is None:
            for err in verrs:
                if emit_output:
                    print(f"MANIFEST ERROR: {err}", file=sys.stderr)
            summary["failures"].append({"id": f"tier{tier}", "failures": verrs})
            _write_summary_json(summary_json, summary)
            return 1
        manifests.append((tier, data))

    workers = max(1, jobs)
    mojo_cmd: Optional[List[str]] = None
    mojo_env: Optional[Dict[str, str]] = None
    mojo_ver = ""
    oracle_sem: Optional[threading.Semaphore] = None
    oracle_cache: Optional[Set[str]] = None
    oracle_cache_lock: Optional[threading.Lock] = None
    oracle_cache_dirty = [False]
    if validate_mojo:
        mojo_cmd, mojo_env = resolve_mojo_env()
        # Cap concurrent `mojo build` oracle processes at 4 for 8 GiB RAM safety.
        oracle_sem = threading.Semaphore(min(workers, 4))
        if use_oracle_cache:
            mojo_ver = _get_mojo_version(mojo_cmd, mojo_env, repo_root)
            oracle_cache = _load_e2e_oracle_cache(mojo_ver)
            oracle_cache_lock = threading.Lock()

    def _exec_one(case: Dict[str, Any]) -> Dict[str, Any]:
        return run_single_case(
            case=case,
            e2e_root=e2e_root,
            mo_check_bin=mo_check_bin,
            validate_mojo=validate_mojo,
            mojo_cmd=mojo_cmd,
            mojo_env=mojo_env,
            repo_root=repo_root,
            base_extra_env=extra_env,
            oracle_sem=oracle_sem,
            oracle_cache=oracle_cache,
            oracle_cache_lock=oracle_cache_lock,
            oracle_cache_dirty=oracle_cache_dirty,
        )

    for tier, manifest in manifests:
        tier_cases = [
            c
            for c in manifest["cases"]
            if (
                selected_features is None
                or c["feature"] in selected_features
                or any(f in selected_features for f in c["features"])
            )
            and (selected_ids is None or c["id"] in selected_ids)
        ]
        # Run non-timing cases in parallel; run max_duration_ms cases in an
        # uncontended serial tail phase so latency budgets never flake.
        parallel_items = [
            (idx, c)
            for idx, c in enumerate(tier_cases)
            if c.get("max_duration_ms") is None
        ]
        serial_timing_items = [
            (idx, c)
            for idx, c in enumerate(tier_cases)
            if c.get("max_duration_ms") is not None
        ]

        results_by_idx: Dict[int, Dict[str, Any]] = {}
        if workers <= 1 or len(parallel_items) <= 1:
            for idx, c in parallel_items:
                results_by_idx[idx] = _exec_one(c)
        else:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                mapped = list(ex.map(lambda it: (it[0], _exec_one(it[1])), parallel_items))
            for idx, res in mapped:
                results_by_idx[idx] = res

        for idx, c in serial_timing_items:
            results_by_idx[idx] = _exec_one(c)

        tier_passed = 0
        tier_failed = 0
        for idx, case in enumerate(tier_cases):
            res = results_by_idx[idx]
            summary["totals"]["selected"] += 1
            if res["oracle"] == "passed":
                summary["oracle"]["passed"] += 1
            elif res["oracle"] == "failed":
                summary["oracle"]["failed"] += 1
            elif res["oracle"] == "skipped":
                summary["oracle"]["skipped"] += 1

            if res["passed"]:
                tier_passed += 1
                summary["totals"]["passed"] += 1
                if emit_output and not quiet:
                    print(f"PASS [T{tier}] {res['id']} ({case['feature']})")
            else:
                tier_failed += 1
                summary["totals"]["failed"] += 1
                summary["failures"].append({"id": res["id"], "failures": res["failures"]})
                if emit_output:
                    print(f"FAIL [T{tier}] {res['id']} ({case['feature']}):", file=sys.stderr)
                    for fmsg in res["failures"]:
                        print(f"  - {fmsg}", file=sys.stderr)

        summary["tiers"][str(tier)] = {
            "total": len(tier_cases),
            "passed": tier_passed,
            "failed": tier_failed,
        }

    if validate_mojo and use_oracle_cache and oracle_cache is not None and oracle_cache_dirty[0]:
        _save_e2e_oracle_cache(mojo_ver, sorted(oracle_cache))

    if summary["totals"]["selected"] == 0:
        msg = "ERROR: no test cases matched selected tier/feature filters"
        if emit_output:
            print(msg, file=sys.stderr)
        summary["failures"].append({"id": "__selection__", "failures": [msg]})
        _write_summary_json(summary_json, summary)
        return 1

    _write_summary_json(summary_json, summary)
    if emit_output:
        tot = summary["totals"]
        print(
            f"E2E summary: {tot['passed']}/{tot['selected']} passed, "
            f"{tot['failed']} failed"
        )
    return 0 if summary["totals"]["failed"] == 0 else 1


def _build_mock_mo_check_script() -> str:
    return '''#!/usr/bin/env python3
from __future__ import annotations
import sys
sys.dont_write_bytecode = True
import json
import os
import re
import time
from pathlib import Path

fault = os.environ.get("MOCK_FAULT", "none")
args = sys.argv[1:]
output_format = "human"
defines = {}
include_dirs = []
paths = []

i = 0
while i < len(args):
    a = args[i]
    if a == "--output-format":
        if i + 1 >= len(args):
            print("mo-check: missing --output-format arg", file=sys.stderr)
            sys.exit(2)
        output_format = args[i + 1]
        i += 2
    elif a.startswith("--output-format="):
        output_format = a.split("=", 1)[1]
        i += 1
    elif a == "-I":
        include_dirs.append(args[i + 1])
        i += 2
    elif a == "-D":
        kv = args[i + 1]
        if "=" in kv:
            k, v = kv.split("=", 1)
            defines[k] = v
        else:
            defines[kv] = "1"
        i += 2
    elif a == "--unknown-flag-mock":
        if fault == "bad_exit2_stdout":
            print("forbidden stdout on exit 2")
        print(f"mo-check: unknown option: {a}", file=sys.stderr)
        sys.exit(2)
    elif a == "--":
        paths.extend(args[i + 1:])
        break
    elif a.startswith("-"):
        print(f"mo-check: unknown option: {a}", file=sys.stderr)
        sys.exit(2)
    else:
        paths.append(a)
        i += 1

if output_format not in ("human", "json"):
    print(f"mo-check: invalid --output-format: {output_format}", file=sys.stderr)
    sys.exit(2)

if not paths:
    print("mo-check: no input paths specified", file=sys.stderr)
    sys.exit(2)

target = Path(paths[0])
if not target.exists():
    print(f"mo-check: path does not exist: {target}", file=sys.stderr)
    sys.exit(2)

if fault == "slow":
    time.sleep(0.35)

diags = []
errors = 0
warnings = 0
exit_code = 0
human_msg = f"Checked {len(paths)} target(s): 0 error(s), 0 warning(s)"

if target.suffix == ".mojoc":
    print(f"mo-check: direct .mojoc CLI input is not supported: {target}", file=sys.stderr)
    sys.exit(2)

text = target.read_text(encoding="utf-8", errors="replace")
imported_pkgs = []
for m in re.finditer(r"^\s*(?:from|import)\s+([A-Za-z_][A-Za-z0-9_]*)", text, re.MULTILINE):
    imported_pkgs.append(m.group(1))

mojoc_target = None
search_roots = [Path(d) for d in include_dirs] + [target.parent]
for pkg in imported_pkgs:
    for root in search_roots:
        cand = root / f"{pkg}.mojoc"
        if cand.is_file():
            mojoc_target = cand
            break
    if mojoc_target is not None:
        break

if mojoc_target is not None:
    raw = mojoc_target.read_bytes()
    if not raw.startswith(b"MPKG"):
        errors = 1
        exit_code = 1
        diags.append({
            "id": 0,
            "severity": "error",
            "code": "mpkg-invalid-magic",
            "message": f"invalid Mojo precompiled file '{mojoc_target.name}': bad magic",
            "custom_else_message": None,
            "span": {"file": str(target), "start_byte": 0, "end_byte": 4, "line": 1, "col": 1},
            "notes": [],
        })
        human_msg = f"error[mpkg-invalid-magic]: invalid Mojo precompiled file '{mojoc_target.name}'"
    elif b"CORRUPT_ZSTD" in raw:
        errors = 1
        exit_code = 1
        diags.append({
            "id": 0,
            "severity": "error",
            "code": "mpkg-zstd-error",
            "message": f"failed to decompress Mojo precompiled file '{mojoc_target.name}': corrupt zstd",
            "custom_else_message": None,
            "span": {"file": str(target), "start_byte": 0, "end_byte": 1, "line": 1, "col": 1},
            "notes": [],
        })
        human_msg = f"error[mpkg-zstd-error]: failed to decompress Mojo precompiled file '{mojoc_target.name}'"
elif "not Deinitable" in text:
    errors = 1
    exit_code = 1
    diags.append({
        "id": 0,
        "severity": "error",
        "code": "E-LINEAR-ABANDONED",
        "message": "linear value abandoned before consumption",
        "custom_else_message": "must consume",
        "span": {"file": str(target), "start_byte": 0, "end_byte": 10, "line": 1, "col": 1},
        "notes": [{"message": "defined here", "span": {"file": str(target), "start_byte": 0, "end_byte": 5, "line": 1, "col": 1}}],
    })
    if fault == "forbid_code":
        errors += 1
        diags.append({
            "id": 1,
            "severity": "error",
            "code": "undefined-member",
            "message": "cascaded bogus error",
            "custom_else_message": None,
            "span": {"file": str(target), "start_byte": 0, "end_byte": 1, "line": 1, "col": 1},
            "notes": [],
        })
    elif fault == "exceed_max_errors":
        errors += 1
        diags.append({
            "id": 1,
            "severity": "error",
            "code": "E-LINEAR-ABANDONED",
            "message": "extra linear error exceeding max_errors budget",
            "custom_else_message": "must consume",
            "span": {"file": str(target), "start_byte": 1, "end_byte": 2, "line": 1, "col": 2},
            "notes": [],
        })
    target_cnt = 999 if fault == "wrong_targets" else len(paths)
    human_msg = (
        "error[E-LINEAR-ABANDONED]: must consume\\n"
        f"Checked {target_cnt} target(s): {errors} error(s), {warnings} warning(s)"
    )
elif "WARN_ORIGIN" in text and defines.get("MODE") == "strict":
    warnings = 1
    exit_code = 0
    diags.append({
        "id": 0,
        "severity": "warning",
        "code": "W-UNSAFE-ORIGIN-ERASURE",
        "message": "unsafe origin erasure",
        "custom_else_message": None,
        "span": {"file": str(target), "start_byte": 0, "end_byte": 5, "line": 1, "col": 1},
        "notes": [],
    })
    human_msg = "warning[W-UNSAFE-ORIGIN-ERASURE]: unsafe origin erasure"
elif "TIMING_TAG" in text:
    diags.append({
        "id": 0,
        "severity": "note",
        "code": "timing-ok",
        "message": "timing check note",
        "custom_else_message": None,
        "span": {"file": str(target), "start_byte": 0, "end_byte": 1, "line": 1, "col": 1},
        "notes": [],
    })
    human_msg = "timing-ok: checked"

if fault == "wrong_exit":
    exit_code = 1 if exit_code == 0 else 0

if output_format == "json":
    if fault == "bad_json":
        print("{invalid_json")
    else:
        summary_errors = errors + 1 if fault == "bad_summary" else errors
        payload = {
            "schema_version": 1,
            "tool": "mo-check",
            "exit_code": exit_code,
            "summary": {"errors": summary_errors, "warnings": warnings},
            "diagnostics": diags,
        }
        print(json.dumps(payload))
else:
    print(human_msg)

sys.exit(exit_code)
'''


def _make_base_case(
    cid: str,
    feature: str,
    features: List[str],
    proj_feats: List[int],
    kind: str,
    fixture: Optional[str],
    args: List[str],
    expect_exit: int,
    check_human: bool = True,
    check_json: bool = True,
    expect_errors_min: int = 0,
    expect_errors_exact: Optional[int] = None,
    max_errors: Optional[int] = None,
    expected_targets: Optional[int] = None,
    expect_warnings_min: int = 0,
    expect_codes: Optional[List[str]] = None,
    forbid_codes: Optional[List[str]] = None,
    expect_substrings: Optional[List[str]] = None,
    expect_custom_else: Optional[str] = None,
    max_duration_ms: Optional[float] = None,
    mojo_oracle: str = "cli_only",
    corrupt_mojoc_spec: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    return {
        "id": cid,
        "feature": feature,
        "features": features,
        "project_features": proj_feats,
        "description": f"Synthetic self-test case {cid}",
        "spec_ref": "SCOPE.md",
        "kind": kind,
        "fixture": fixture,
        "args": args,
        "expect_exit": expect_exit,
        "check_human": check_human,
        "check_json": check_json,
        "expect_errors_min": expect_errors_min,
        "expect_errors_exact": expect_errors_exact,
        "max_errors": max_errors,
        "expected_targets": expected_targets,
        "expect_warnings_min": expect_warnings_min,
        "expect_codes": expect_codes if expect_codes is not None else [],
        "forbid_codes": forbid_codes if forbid_codes is not None else [],
        "expect_substrings": expect_substrings if expect_substrings is not None else [],
        "expect_custom_else": expect_custom_else,
        "max_duration_ms": max_duration_ms,
        "mojo_oracle": mojo_oracle,
        "corrupt_mojoc_spec": corrupt_mojoc_spec,
    }


def run_self_test_mock(quiet: bool = False, summary_json: Optional[str] = None) -> int:
    # Still enforce hygiene on the repo's tests/e2e/ directory itself.
    repo_hygiene_errs = check_e2e_hygiene(E2E_DIR)
    if repo_hygiene_errs:
        for err in repo_hygiene_errs:
            print(f"SELF-TEST HYGIENE ERROR: {err}", file=sys.stderr)
        return 1

    with tempfile.TemporaryDirectory(prefix="mo_e2e_selftest_") as tmp_str:
        tmp_dir = Path(tmp_str)
        mock_bin = tmp_dir / "mock_mo_check.py"
        mock_bin.write_text(_build_mock_mo_check_script(), encoding="utf-8")
        mock_bin.chmod(mock_bin.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

        e2e_root = tmp_dir / "e2e_root"
        for t in VALID_TIERS:
            (e2e_root / f"tier{t}").mkdir(parents=True, exist_ok=True)

        (e2e_root / "tier1" / "hello.mojo").write_text("def main():\n    pass\n", encoding="utf-8")
        (e2e_root / "tier2" / "linear.mojo.fixture").write_text(
            "struct Lin(not Deinitable else \"must consume\"):\n    pass\n",
            encoding="utf-8",
        )
        (e2e_root / "tier3" / "timing.mojo").write_text("# TIMING_TAG\n", encoding="utf-8")
        inc_dir = e2e_root / "tier4" / "inc"
        inc_dir.mkdir(parents=True, exist_ok=True)
        (e2e_root / "tier4" / "multi.mojo").write_text("# WARN_ORIGIN\n", encoding="utf-8")

        manifests = {
            1: {
                "schema_version": 1,
                "tier": 1,
                "name": "mock_tier1",
                "cases": [
                    _make_base_case(
                        cid="ST-T1-PASS",
                        feature="F01",
                        features=["F01"],
                        proj_feats=[2],
                        kind="file",
                        fixture="tier1/hello.mojo",
                        args=["--output-format", "json", "{FIXTURE}"],
                        expect_exit=0,
                        expect_errors_exact=0,
                        expect_substrings=["0 error(s)"],
                    ),
                    _make_base_case(
                        cid="ST-T1-EXIT2",
                        feature="F01",
                        features=["F01"],
                        proj_feats=[2],
                        kind="cli",
                        fixture=None,
                        args=["--unknown-flag-mock"],
                        expect_exit=2,
                        check_human=True,
                        check_json=False,
                        expect_substrings=["unknown option"],
                    ),
                ],
            },
            2: {
                "schema_version": 1,
                "tier": 2,
                "name": "mock_tier2",
                "cases": [
                    _make_base_case(
                        cid="ST-T2-LINEAR",
                        feature="F17",
                        features=["F17", "F02"],
                        proj_feats=[21, 22],
                        kind="fixture_copy",
                        fixture="tier2/linear.mojo.fixture",
                        args=["{FIXTURE}"],
                        expect_exit=1,
                        expect_errors_min=1,
                        expect_errors_exact=None,
                        max_errors=1,
                        expected_targets=1,
                        expect_codes=["E-LINEAR-ABANDONED"],
                        forbid_codes=["undefined-member"],
                        expect_custom_else="must consume",
                    ),
                    _make_base_case(
                        cid="ST-T2-BADMAGIC",
                        feature="F04",
                        features=["F04"],
                        proj_feats=[9],
                        kind="corrupt_mojoc",
                        fixture=None,
                        args=["-I", "{TEMP_DIR}", "{FIXTURE}"],
                        expect_exit=1,
                        expect_errors_min=1,
                        expect_codes=["mpkg-invalid-magic"],
                        mojo_oracle="corrupt_mojoc",
                        corrupt_mojoc_spec={
                            "mode": "bad_magic",
                            "mojoc_relpath": "badpkg.mojoc",
                            "extra_files": {
                                "caller.mojo": "from badpkg import x\n\ndef main():\n    pass\n"
                            },
                            "caller_file": "caller.mojo",
                        },
                    ),
                    _make_base_case(
                        cid="ST-T2-CORRUPTZSTD",
                        feature="F04",
                        features=["F04"],
                        proj_feats=[9],
                        kind="corrupt_mojoc",
                        fixture=None,
                        args=["-I", "{TEMP_DIR}", "{FIXTURE}"],
                        expect_exit=1,
                        expect_errors_min=1,
                        expect_codes=["mpkg-zstd-error"],
                        mojo_oracle="corrupt_mojoc",
                        corrupt_mojoc_spec={
                            "mode": "corrupt_zstd",
                            "mojoc_relpath": "badzstd.mojoc",
                            "extra_files": {
                                "caller.mojo": "from badzstd import x\n\ndef main():\n    pass\n"
                            },
                            "caller_file": "caller.mojo",
                        },
                    ),
                ],
            },
            3: {
                "schema_version": 1,
                "tier": 3,
                "name": "mock_tier3",
                "cases": [
                    _make_base_case(
                        cid="ST-T3-TIMING",
                        feature="F05",
                        features=["F05", "F02"],
                        proj_feats=[5, 10],
                        kind="file",
                        fixture="tier3/timing.mojo",
                        args=["{FIXTURE}"],
                        expect_exit=0,
                        expect_codes=["timing-ok"],
                        expect_substrings=["timing-ok"],
                        max_duration_ms=150,
                    ),
                ],
            },
            4: {
                "schema_version": 1,
                "tier": 4,
                "name": "mock_tier4",
                "cases": [
                    _make_base_case(
                        cid="ST-T4-MULTIFLAG",
                        feature="F10",
                        features=["F10", "F15"],
                        proj_feats=[15, 20],
                        kind="file",
                        fixture="tier4/multi.mojo",
                        args=["-I", "{REPO_ROOT}", "-D", "MODE=strict", "{FIXTURE}"],
                        expect_exit=0,
                        expect_errors_exact=0,
                        expect_warnings_min=1,
                        expect_codes=["W-UNSAFE-ORIGIN-ERASURE"],
                    ),
                ],
            },
        }
        for tier_num, mdata in manifests.items():
            (e2e_root / f"tier{tier_num}" / "manifest.json").write_text(
                json.dumps(mdata, indent=2), encoding="utf-8"
            )

        # Verify all 11 corrupt_mojoc modes + Python zstd raw frame fallback cleanly materialize.
        all_corrupt_modes = (
            "bad_magic",
            "truncated",
            "invalid_header_size",
            "invalid_version",
            "invalid_checksum",
            "corrupt_zstd",
            "invalid_mlir_magic",
            "invalid_mlir_version",
            "mlir_decode_error",
            "skewed_strata",
            "invalid_mount",
        )
        for cmode in all_corrupt_modes:
            cdir = tmp_dir / f"corrupt_check_{cmode}"
            cdir.mkdir(parents=True, exist_ok=True)
            out_path = materialize_corrupt_mojoc(
                cdir,
                {
                    "mode": cmode,
                    "force_python_zstd_fallback": True,
                    "extra_files": {"badpkg/__init__.mojo": ""} if cmode == "invalid_mount" else None,
                },
            )
            if not out_path.is_file() or out_path.stat().st_size == 0:
                print(f"SELF-TEST FAIL: corrupt_mojoc mode {cmode} produced empty file", file=sys.stderr)
                return 1

        # Positive self-tests
        st_summary = tmp_dir / "st_summary.json"
        rc_pos = run_suite(
            e2e_root=e2e_root,
            mo_check_bin=mock_bin,
            selected_tiers=[1, 2, 3, 4],
            selected_features=None,
            quiet=quiet,
            validate_mojo=False,
            summary_json=str(st_summary),
            repo_root=REPO_ROOT,
            extra_env={"MOCK_FAULT": "none"},
            hygiene_dir=E2E_DIR,
            emit_output=not quiet,
        )
        if rc_pos != 0:
            print("SELF-TEST FAIL: positive mock suite failed", file=sys.stderr)
            return 1
        sdata = json.loads(st_summary.read_text(encoding="utf-8"))
        if sdata["totals"]["passed"] != 7 or sdata["totals"]["failed"] != 0:
            print(f"SELF-TEST FAIL: unexpected summary totals: {sdata['totals']}", file=sys.stderr)
            return 1

        # Feature filter test
        feat_summary = tmp_dir / "feat_summary.json"
        rc_feat = run_suite(
            e2e_root=e2e_root,
            mo_check_bin=mock_bin,
            selected_tiers=[1, 2, 3, 4],
            selected_features={"F01"},
            quiet=True,
            validate_mojo=False,
            summary_json=str(feat_summary),
            repo_root=REPO_ROOT,
            extra_env={"MOCK_FAULT": "none"},
            hygiene_dir=E2E_DIR,
            emit_output=False,
        )
        fdata = json.loads(feat_summary.read_text(encoding="utf-8"))
        if rc_feat != 0 or fdata["totals"]["selected"] != 2:
            print(f"SELF-TEST FAIL: --feature F01 expected 2 selected, got {fdata['totals']}", file=sys.stderr)
            return 1

        # ID filter test
        id_summary = tmp_dir / "id_summary.json"
        rc_id = run_suite(
            e2e_root=e2e_root,
            mo_check_bin=mock_bin,
            selected_tiers=[1, 2, 3, 4],
            selected_features=None,
            quiet=True,
            validate_mojo=False,
            summary_json=str(id_summary),
            repo_root=REPO_ROOT,
            extra_env={"MOCK_FAULT": "none"},
            hygiene_dir=E2E_DIR,
            emit_output=False,
            selected_ids={"ST-T2-LINEAR"},
        )
        idata = json.loads(id_summary.read_text(encoding="utf-8"))
        if rc_id != 0 or idata["totals"]["selected"] != 1:
            print(f"SELF-TEST FAIL: --id ST-T2-LINEAR expected 1 selected, got {idata['totals']}", file=sys.stderr)
            return 1

        # Negative self-tests: runner MUST return 1 for each injected fault.
        for fault_name in (
            "bad_json",
            "wrong_exit",
            "forbid_code",
            "exceed_max_errors",
            "wrong_targets",
            "slow",
            "bad_exit2_stdout",
            "bad_summary",
        ):
            rc_neg = run_suite(
                e2e_root=e2e_root,
                mo_check_bin=mock_bin,
                selected_tiers=[1, 2, 3, 4],
                selected_features=None,
                quiet=True,
                validate_mojo=False,
                summary_json=None,
                repo_root=REPO_ROOT,
                extra_env={"MOCK_FAULT": fault_name},
                hygiene_dir=E2E_DIR,
                emit_output=False,
            )
            if rc_neg != 1:
                print(
                    f"SELF-TEST FAIL: negative check MOCK_FAULT={fault_name} returned {rc_neg}, expected 1",
                    file=sys.stderr,
                )
                return 1

        # Negative check: missing manifest in non-mock mode returns 1
        missing_root = tmp_dir / "missing_manifest_root"
        missing_root.mkdir(parents=True, exist_ok=True)
        rc_missing = run_suite(
            e2e_root=missing_root,
            mo_check_bin=mock_bin,
            selected_tiers=[1],
            selected_features=None,
            quiet=True,
            validate_mojo=False,
            summary_json=None,
            repo_root=REPO_ROOT,
            hygiene_dir=E2E_DIR,
            emit_output=False,
        )
        if rc_missing != 1:
            print(
                f"SELF-TEST FAIL: missing manifest check returned {rc_missing}, expected 1",
                file=sys.stderr,
            )
            return 1

        if summary_json:
            _write_summary_json(
                summary_json,
                {
                    "schema_version": 1,
                    "self_test": {
                        "passed": True,
                        "positive_cases": sdata["totals"]["passed"],
                        "negative_faults_verified": 9,
                        "corrupt_mojoc_modes_verified": len(all_corrupt_modes),
                    },
                },
            )

    print("E2E self-test (mock + negative validators + corrupt_mojoc) PASSED")
    return 0


def parse_features(
    raw_features: Sequence[str], parser: argparse.ArgumentParser
) -> Optional[Set[str]]:
    if not raw_features:
        return None
    selected: Set[str] = set()
    for item in raw_features:
        parts = item.split(",")
        for part in parts:
            tok = part.strip()
            if not tok or tok not in VALID_FEATURES:
                parser.error(
                    f"invalid --feature {tok!r} (expected F01..F18, repeatable or comma-separated)"
                )
            selected.add(tok)
    return selected


def parse_ids(
    raw_ids: Sequence[str], parser: argparse.ArgumentParser
) -> Optional[Set[str]]:
    if not raw_ids:
        return None
    selected: Set[str] = set()
    for item in raw_ids:
        for part in item.split(","):
            tok = part.strip()
            if not tok:
                parser.error("invalid empty --id value")
            selected.add(tok)
    return selected


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Opaque-box E2E test runner for mo-lsp (bin/mo-check)."
    )
    parser.add_argument(
        "--tier",
        choices=("1", "2", "3", "4", "all"),
        default="all",
        help="Select E2E tier to run (default: all).",
    )
    parser.add_argument(
        "--mo-check",
        dest="mo_check",
        default=None,
        help="Path to mo-check binary (default: bin/mo-check).",
    )
    parser.add_argument(
        "--bin",
        dest="bin_alias",
        default=None,
        help="Alias for --mo-check (must match --mo-check if both provided).",
    )
    parser.add_argument(
        "--feature",
        action="append",
        default=[],
        help="Filter by feature ID (F01..F18); repeatable and comma-separated.",
    )
    parser.add_argument(
        "--id",
        dest="case_ids",
        action="append",
        default=[],
        help="Filter by exact case ID; repeatable and comma-separated.",
    )
    parser.add_argument(
        "-j",
        "--jobs",
        type=int,
        default=DEFAULT_JOBS,
        help=f"Parallel worker threads for non-timing cases (default: {DEFAULT_JOBS}).",
    )
    parser.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="Suppress per-case PASS lines.",
    )
    parser.add_argument(
        "--validate-mojo",
        action="store_true",
        help="Validate mojo_oracle=='compile_pass' fixtures with `mojo build --emit llvm`.",
    )
    parser.add_argument(
        "--no-oracle-cache",
        action="store_true",
        help="Bypass /tmp/mo_check_bin_cache/e2e_oracle.json when --validate-mojo is set.",
    )
    parser.add_argument(
        "--self-test-mock",
        action="store_true",
        help="Run isolated temp mock self-test suite (skips repo manifests).",
    )
    parser.add_argument(
        "--summary-json",
        default=None,
        help="Write structured JSON run summary to <path>.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.mo_check is not None and args.bin_alias is not None:
        if args.mo_check != args.bin_alias:
            parser.error(
                f"conflicting --mo-check ({args.mo_check!r}) and --bin ({args.bin_alias!r}) values"
            )

    selected_features = parse_features(args.feature, parser)
    selected_ids = parse_ids(args.case_ids, parser)
    selected_tiers = list(VALID_TIERS) if args.tier == "all" else [int(args.tier)]

    if args.self_test_mock:
        return run_self_test_mock(quiet=args.quiet, summary_json=args.summary_json)

    raw_bin = (
        args.mo_check
        if args.mo_check is not None
        else (args.bin_alias if args.bin_alias is not None else "bin/mo-check")
    )
    mo_check_bin, bin_err = resolve_mo_check_bin(raw_bin)
    if bin_err is not None or mo_check_bin is None:
        print(f"ERROR: {bin_err}", file=sys.stderr)
        _write_summary_json(
            args.summary_json,
            {
                "schema_version": 1,
                "e2e_root": str(E2E_DIR),
                "mo_check": raw_bin,
                "totals": {"selected": 0, "passed": 0, "failed": 0},
                "failures": [{"id": "__binary__", "failures": [bin_err or "missing binary"]}],
            },
        )
        return 1

    return run_suite(
        e2e_root=E2E_DIR,
        mo_check_bin=mo_check_bin,
        selected_tiers=selected_tiers,
        selected_features=selected_features,
        quiet=args.quiet,
        validate_mojo=args.validate_mojo,
        summary_json=args.summary_json,
        repo_root=REPO_ROOT,
        jobs=max(1, args.jobs),
        use_oracle_cache=not args.no_oracle_cache,
        selected_ids=selected_ids,
    )


if __name__ == "__main__":
    sys.exit(main())
