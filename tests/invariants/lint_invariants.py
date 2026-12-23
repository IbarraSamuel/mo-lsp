#!/usr/bin/env python3
"""Static invariant linter for mo-lsp."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
CMD_DIR = REPO_ROOT / "cmd"
TESTS_DIR = REPO_ROOT / "tests"
INVARIANTS_DIR = TESTS_DIR / "invariants"

BANNED_UNKNOWN_RE = re.compile(r"\b(UnknownType|TYPE_UNKNOWN)\b|TypeKind\.Unknown\b")
STUB_FILENAME_RE = re.compile(r"(?i)(std_stubs|std_pack|mopack)")
BANNED_STUB_REF_RE = re.compile(r"\b(MOPACK02|std_stubs)\b")

# Canonical + legacy Mojo stdlib type/trait catalog mirrored from
# `src/mo_check/ir/std_symbols.mojo::StdSymbols.classify_name`.
STDLIB_TYPE_TRAIT_NAMES: frozenset[str] = frozenset(
    {
        "AddressSpace",
        "AnyOrigin",
        "AnyTrivialRegType",
        "AnyType",
        "ArcPointer",
        "Array",
        "BFloat16",
        "Bool",
        "Boolable",
        "Byte",
        "Comparable",
        "CompilationTarget",
        "ContiguousSlice",
        "Copyable",
        "Coroutine",
        "DType",
        "Defaultable",
        "Deinitable",
        "Deque",
        "Dict",
        "EnumLike",
        "Equatable",
        "Error",
        "ExplicitlyCopyable",
        "ExternalOrigin",
        "Float16",
        "Float32",
        "Float4_e2m1fn",
        "Float64",
        "Float8_e4m3fn",
        "Float8_e4m3fnuz",
        "Float8_e5m2",
        "Float8_e5m2fnuz",
        "Float8_e8m0fnu",
        "FloatLiteral",
        "Hashable",
        "ImmAnyOrigin",
        "ImmExternalOrigin",
        "ImmOpaquePointer",
        "ImmOrigin",
        "ImmPointer",
        "ImmSpan",
        "ImmStaticOrigin",
        "ImmUnsafeAnyOrigin",
        "ImmUnsafePointer",
        "ImmUnsafeUntrackedOrigin",
        "ImmUntrackedOrigin",
        "ImmutAnyOrigin",
        "ImmutExternalOrigin",
        "ImmutOpaquePointer",
        "ImmutOrigin",
        "ImmutPointer",
        "ImmutSpan",
        "ImmutStaticOrigin",
        "ImmutUnsafeAnyOrigin",
        "ImmutUnsafePointer",
        "ImmutUnsafeUntrackedOrigin",
        "ImmutUntrackedOrigin",
        "ImplicitlyCopyable",
        "ImplicitlyDestructible",
        "Indexer",
        "InlineArray",
        "Int",
        "Int128",
        "Int16",
        "Int256",
        "Int32",
        "Int64",
        "Int8",
        "IntLiteral",
        "KeyElement",
        "KeywordDict",
        "KwargsDict",
        "List",
        "MaybeUninit",
        "Movable",
        "MutAnyOrigin",
        "MutExternalOrigin",
        "MutOpaquePointer",
        "MutOrigin",
        "MutPointer",
        "MutSpan",
        "MutStaticOrigin",
        "MutUnsafeAnyOrigin",
        "MutUnsafePointer",
        "MutUnsafeUntrackedOrigin",
        "MutUntrackedOrigin",
        "Never",
        "NoneType",
        "OpaquePointer",
        "Optional",
        "OptionalReg",
        "Origin",
        "OriginSet",
        "OwnedKwargsDict",
        "OwnedPointer",
        "ParameterList",
        "Pointer",
        "RaisingCoroutine",
        "Reflected",
        "RegisterPassable",
        "SIMD",
        "SIMDLength",
        "Scalar",
        "Set",
        "Sized",
        "Slice",
        "Some",
        "Span",
        "StaticConstantOrigin",
        "StaticOrigin",
        "StaticString",
        "String",
        "StringDict",
        "StringLiteral",
        "StringSlice",
        "StringSpan",
        "TrivialRegisterPassable",
        "Tuple",
        "TypeList",
        "UInt",
        "UInt128",
        "UInt16",
        "UInt256",
        "UInt32",
        "UInt64",
        "UInt8",
        "UnknownDestructibility",
        "UnsafeAnyOrigin",
        "UnsafePointer",
        "UnsafeUntrackedOrigin",
        "UntrackedOrigin",
        "Variadic",
        "VariadicList",
        "VariadicListMem",
        "VariadicPack",
        "Variant",
        "Writable",
        "_AnyType",
        "_NoneType",
        "_Origin",
        "__MLIRType",
    }
)

_STDLIB_ALT = "|".join(re.escape(n) for n in sorted(STDLIB_TYPE_TRAIT_NAMES))
RAW_STDLIB_STRING_RE = re.compile(
    rf"(?:==|!=)\s*([\"'])({_STDLIB_ALT})\1"
    rf"|([\"'])({_STDLIB_ALT})\3\s*(?:==|!=)"
    rf"|\bcase\s+([\"'])({_STDLIB_ALT})\5"
    rf"|\.(?:lookup|intern)\(\s*([\"'])({_STDLIB_ALT})\7\s*\)"
)
STDLIB_STRING_SCAN_PACKAGES = (
    "mojoc",
    "vfs",
    "loader",
    "eval",
    "sema",
    "lifetimes",
    "index",
    "driver",
    "workspace",
    "query",
    "lsp",
    "cli",
)
STDLIB_STRING_EXCLUDED_RELS = frozenset(
    {
        "mo_check/ir/std_symbols.mojo",
        "mo_check/ir/interner.mojo",
    }
)

BINARY_MAGICS = (
    b"\x7fELF",
    b"\xfe\xed\xfa\xce",
    b"\xce\xfa\xed\xfe",
    b"\xfe\xed\xfa\xcf",
    b"\xcf\xfa\xed\xfe",
    b"\xca\xfe\xba\xbe",
    b"\xbe\xba\xfe\xca",
)

REQUIRED_GITIGNORE_ENTRIES = (
    ".pixi/*",
    "!.pixi/config.toml",
    "build/",
    "bin/",
    "*.mojoc",
    "*.mojopkg",
    "__pycache__/",
    "*.pyc",
    ".pytest_cache/",
    ".agents/",
    ".mojo_cache/",
    "*.ll",
    "*.o",
    ".DS_Store",
    "*.swp",
)


def is_mojo_file(path: Path) -> bool:
    return path.suffix == ".mojo" or path.name.endswith(".🔥")


def _safe_rel(path: Path) -> Path:
    try:
        return path.relative_to(REPO_ROOT)
    except ValueError:
        return path


def _add_violation(violations: list[str], msg: str) -> None:
    if msg not in violations:
        violations.append(msg)


def _is_broken_symlink(path: Path) -> bool:
    return path.is_symlink() and not path.exists()


def _is_under_src_or_tests(path: Path) -> bool:
    return (
        path == SRC_DIR
        or SRC_DIR in path.parents
        or path == CMD_DIR
        or CMD_DIR in path.parents
        or path == TESTS_DIR
        or TESTS_DIR in path.parents
    )


def _has_binary_magic(path: Path) -> bool:
    try:
        with open(path, "rb") as fh:
            head = fh.read(4)
    except OSError:
        return False
    return any(head.startswith(magic) for magic in BINARY_MAGICS)


def _walk_safe(
    base: Path,
    violations: list[str],
    *,
    exclude_dir_names: tuple[str, ...] = (".git", ".pixi"),
    skip_dirs: tuple[Path, ...] = (),
    report_broken_only_under_src_tests: bool = False,
):
    if _is_broken_symlink(base):
        if not report_broken_only_under_src_tests or _is_under_src_or_tests(base):
            _add_violation(violations, f"broken symlink in repo: {_safe_rel(base)}")
        return
    if not base.is_dir():
        return

    visited: set[str] = {os.path.realpath(base)}
    for root, dirs, files in os.walk(base, followlinks=True):
        root_path = Path(root)
        if any(root_path == s or s in root_path.parents for s in skip_dirs):
            dirs[:] = []
            continue

        kept_dirs: list[str] = []
        for d in sorted(dirs):
            if d in exclude_dir_names:
                continue
            d_path = root_path / d
            if _is_broken_symlink(d_path):
                if not report_broken_only_under_src_tests or _is_under_src_or_tests(
                    d_path
                ):
                    _add_violation(
                        violations, f"broken symlink in repo: {_safe_rel(d_path)}"
                    )
                continue
            if any(d_path == s or s in d_path.parents for s in skip_dirs):
                continue
            real_d = os.path.realpath(d_path)
            if real_d in visited:
                continue
            visited.add(real_d)
            kept_dirs.append(d)
        dirs[:] = kept_dirs

        valid_files: list[Path] = []
        for name in sorted(files):
            p = root_path / name
            if _is_broken_symlink(p):
                if not report_broken_only_under_src_tests or _is_under_src_or_tests(p):
                    _add_violation(
                        violations, f"broken symlink in repo: {_safe_rel(p)}"
                    )
                continue
            if not p.is_file():
                continue
            valid_files.append(p)

        yield root_path, kept_dirs, valid_files


def check_no_unknown_types(violations: list[str]) -> None:
    if _is_broken_symlink(SRC_DIR):
        _add_violation(violations, f"broken symlink in repo: {_safe_rel(SRC_DIR)}")
        return
    if not SRC_DIR.is_dir():
        _add_violation(violations, "missing src/ directory")
        return
    for scan_root in (SRC_DIR, CMD_DIR):
        if _is_broken_symlink(scan_root):
            _add_violation(
                violations, f"broken symlink in repo: {_safe_rel(scan_root)}"
            )
            continue
        if not scan_root.is_dir():
            continue
        for _root_path, _dirs, files in _walk_safe(scan_root, violations):
            for p in files:
                if not is_mojo_file(p):
                    continue
                try:
                    text = p.read_text(encoding="utf-8")
                except (UnicodeDecodeError, OSError):
                    continue
                for lineno, line in enumerate(text.splitlines(), start=1):
                    m = BANNED_UNKNOWN_RE.search(line)
                    if m:
                        rel = _safe_rel(p)
                        _add_violation(
                            violations,
                            f"banned unknown type fallback '{m.group(0)}' at {rel}:{lineno}",
                        )


def _strip_mojo_comments_and_docstrings(text: str) -> str:
    """Replace `#` comments and triple-quoted docstrings with spaces while
    preserving exact newline positions for accurate line reporting."""
    out: list[str] = []
    i = 0
    n = len(text)
    in_triple: str | None = None
    in_single: str | None = None
    while i < n:
        ch = text[i]
        if in_triple is not None:
            if ch == "\\" and i + 1 < n:
                out.append(" ")
                out.append("\n" if text[i + 1] == "\n" else " ")
                i += 2
                continue
            if text[i : i + 3] == in_triple:
                out.append("   ")
                in_triple = None
                i += 3
                continue
            out.append("\n" if ch == "\n" else " ")
            i += 1
            continue
        if in_single is not None:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(text[i + 1])
                i += 2
                continue
            if ch == in_single or ch == "\n":
                in_single = None
            i += 1
            continue
        if ch == "#":
            while i < n and text[i] != "\n":
                out.append(" ")
                i += 1
            continue
        if text[i : i + 3] in ('"""', "'''"):
            in_triple = text[i : i + 3]
            out.append("   ")
            i += 3
            continue
        if ch in ('"', "'"):
            in_single = ch
            out.append(ch)
            i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def check_no_raw_stdlib_string_matches(violations: list[str]) -> None:
    """Enforce Tier-B `StdSymbols` / `StdSymbolKind` usage across all compiler
    layers (`mojoc`, `loader`, `eval`, `sema`, `lifetimes`, `driver`, `cli`).

    Canonical classification tables live solely in `ir/std_symbols.mojo` and
    `ir/interner.mojo`; downstream layers must not compare against or
    intern/lookup raw stdlib type/trait strings.
    """
    mo_check_dir = SRC_DIR / "mo_check"
    if not mo_check_dir.is_dir():
        return
    for pkg in STDLIB_STRING_SCAN_PACKAGES:
        pkg_dir = mo_check_dir / pkg
        if _is_broken_symlink(pkg_dir):
            _add_violation(violations, f"broken symlink in repo: {_safe_rel(pkg_dir)}")
            continue
        if not pkg_dir.is_dir():
            continue
        for _root_path, _dirs, files in _walk_safe(pkg_dir, violations):
            for p in files:
                if not is_mojo_file(p):
                    continue
                try:
                    rel_src = p.relative_to(SRC_DIR).as_posix()
                except ValueError:
                    rel_src = p.as_posix()
                if rel_src in STDLIB_STRING_EXCLUDED_RELS:
                    continue
                try:
                    text = p.read_text(encoding="utf-8")
                except (UnicodeDecodeError, OSError):
                    continue
                stripped = _strip_mojo_comments_and_docstrings(text)
                for m in RAW_STDLIB_STRING_RE.finditer(stripped):
                    sym_name = next(
                        g
                        for g in (m.group(2), m.group(4), m.group(6), m.group(8))
                        if g is not None
                    )
                    lineno = stripped.count("\n", 0, m.start()) + 1
                    rel = _safe_rel(p)
                    snippet = " ".join(m.group(0).split())
                    _add_violation(
                        violations,
                        f"raw stdlib type/trait string match '{sym_name}' "
                        f"({snippet}) at {rel}:{lineno}; use StdSymbols / StdSymbolKind",
                    )


def check_pure_namespace_layout(violations: list[str]) -> None:
    """Enforce pure-namespace src/mo_check/ (no root __init__.mojo) and cmd/ CLI entrypoint."""
    for forbidden in (
        SRC_DIR / "mo_check" / "__init__.mojo",
        SRC_DIR / "mo_check" / "__init__.🔥",
        SRC_DIR / "mo_check_cli.mojo",
    ):
        if forbidden.exists() or forbidden.is_symlink():
            _add_violation(
                violations,
                f"pure-namespace violation (must not exist): {_safe_rel(forbidden)}",
            )


def check_no_stubs_or_mojoc(violations: list[str]) -> None:
    for root_path, dirs, files in _walk_safe(
        REPO_ROOT,
        violations,
        exclude_dir_names=(".git", ".pixi"),
        report_broken_only_under_src_tests=True,
    ):
        for d in dirs:
            d_path = root_path / d
            if STUB_FILENAME_RE.search(d):
                _add_violation(
                    violations,
                    f"banned stub-named directory in repo: {_safe_rel(d_path)}",
                )
        for p in files:
            rel = _safe_rel(p)
            if STUB_FILENAME_RE.search(p.name):
                _add_violation(violations, f"banned stub-named file in repo: {rel}")
            if p.suffix in (".mojoc", ".mojopkg"):
                _add_violation(
                    violations, f"banned precompiled binary artifact in repo: {rel}"
                )

    for base_dir in (SRC_DIR, CMD_DIR, TESTS_DIR):
        if _is_broken_symlink(base_dir):
            _add_violation(
                violations, f"broken symlink in repo: {_safe_rel(base_dir)}"
            )
            continue
        if not base_dir.is_dir():
            continue
        for _root_path, _dirs, files in _walk_safe(
            base_dir,
            violations,
            skip_dirs=(INVARIANTS_DIR,),
        ):
            for p in files:
                if _has_binary_magic(p):
                    _add_violation(
                        violations,
                        f"native binary executable under src/tests: {_safe_rel(p)}",
                    )
                    continue
                if p.suffix not in (
                    ".mojo",
                    ".py",
                    ".json",
                    ".toml",
                    ".sh",
                ) and not p.name.endswith(".🔥"):
                    continue
                try:
                    text = p.read_text(encoding="utf-8")
                except (UnicodeDecodeError, OSError):
                    continue
                for lineno, line in enumerate(text.splitlines(), start=1):
                    m = BANNED_STUB_REF_RE.search(line)
                    if m:
                        rel = _safe_rel(p)
                        _add_violation(
                            violations,
                            f"banned stub reference '{m.group(0)}' at {rel}:{lineno}",
                        )


def check_git_tracked_hygiene(violations: list[str]) -> None:
    proc = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "ls-files", "-z"],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        err_msg = proc.stderr.decode("utf-8", errors="replace").strip()
        _add_violation(violations, f"git ls-files failed: {err_msg}")
        return

    for raw_rel in proc.stdout.split(b"\x00"):
        if not raw_rel:
            continue
        rel_str = raw_rel.decode("utf-8", errors="surrogateescape")
        if (
            rel_str.startswith(".agents/")
            or rel_str == ".agents"
            or rel_str.startswith("bin/")
            or rel_str.startswith("build/")
            or (rel_str.startswith(".pixi/") and rel_str != ".pixi/config.toml")
            or "/__pycache__/" in rel_str
            or rel_str.startswith("__pycache__/")
            or rel_str.endswith((".mojoc", ".mojopkg", ".pyc", ".DS_Store", ".ll", ".o"))
        ):
            _add_violation(violations, f"tracked artifact/metadata violation: {rel_str}")
            continue

        full = REPO_ROOT / rel_str
        if full.is_file() and _has_binary_magic(full):
            _add_violation(violations, f"tracked native binary executable: {rel_str}")

    untracked_proc = subprocess.run(
        [
            "git",
            "-C",
            str(REPO_ROOT),
            "ls-files",
            "-z",
            "--others",
            "--exclude-standard",
        ],
        capture_output=True,
        check=False,
    )
    if untracked_proc.returncode != 0:
        err_msg = untracked_proc.stderr.decode("utf-8", errors="replace").strip()
        _add_violation(violations, f"git ls-files --others failed: {err_msg}")
        return

    for raw_rel in untracked_proc.stdout.split(b"\x00"):
        if not raw_rel:
            continue
        rel_str = raw_rel.decode("utf-8", errors="surrogateescape")
        if (
            rel_str == ".git"
            or rel_str.startswith(".git/")
            or rel_str == ".pixi"
            or rel_str.startswith(".pixi/")
            or rel_str == "bin"
            or rel_str.startswith("bin/")
            or rel_str == "build"
            or rel_str.startswith("build/")
        ):
            continue
        full = REPO_ROOT / rel_str
        if full.is_file() and _has_binary_magic(full):
            _add_violation(violations, f"untracked native binary executable: {rel_str}")


def check_gitignore_coverage(violations: list[str]) -> None:
    gi = REPO_ROOT / ".gitignore"
    if not gi.is_file():
        violations.append("missing .gitignore file")
        return
    lines = {line.strip() for line in gi.read_text(encoding="utf-8").splitlines()}
    for entry in REQUIRED_GITIGNORE_ENTRIES:
        if entry not in lines:
            violations.append(f".gitignore missing required entry: {entry}")


def main() -> int:
    violations: list[str] = []
    check_no_unknown_types(violations)
    check_no_raw_stdlib_string_matches(violations)
    check_pure_namespace_layout(violations)
    check_no_stubs_or_mojoc(violations)
    check_git_tracked_hygiene(violations)
    check_gitignore_coverage(violations)

    if violations:
        print("Static invariant lint FAILED:", file=sys.stderr)
        for v in violations:
            print(f"  - {v}", file=sys.stderr)
        return 1

    print(
        "Static invariant lint PASSED "
        "(UnknownType=0, TYPE_UNKNOWN=0, raw_stdlib_strings=0, stubs=0, git hygiene OK)."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
