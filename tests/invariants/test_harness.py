#!/usr/bin/env python3
"""Self-tests for M0 invariant linter, format check, differential harness, and build cache."""

from __future__ import annotations

import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
INVARIANTS_DIR = Path(__file__).resolve().parent


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _init_git_repo(root: Path) -> None:
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=root, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=root, check=True)
    (root / ".gitignore").write_text(
        "\n".join(
            [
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
            ]
        )
        + "\n",
        encoding="utf-8",
    )


class FormatCheckTests(unittest.TestCase):
    def _run_check_format(self, fake_repo: Path) -> tuple[int, str, str]:
        mod = _load_module("test_check_format_mod", INVARIANTS_DIR / "check_format.py")
        mod.REPO_ROOT = fake_repo
        mod.BIN_CACHE_DIR = fake_repo / ".tmp_fmt_cache"
        mod.FMT_CACHE_PATH = mod.BIN_CACHE_DIR / "fmt_clean.json"
        mod.CHECK_ROOTS = (
            fake_repo / "src",
            fake_repo / "tests" / "unit",
            fake_repo / "tests" / "differential" / "fixtures" / "positive",
        )
        pixi_env = REPO_ROOT / ".pixi" / "envs" / "default"
        pixi_mojo = pixi_env / "bin" / "mojo"
        if pixi_mojo.is_file() and os.access(pixi_mojo, os.X_OK):
            env = os.environ.copy()
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            env["PATH"] = f"{pixi_env / 'bin'}:{env.get('PATH', '')}"
            env["CONDA_PREFIX"] = str(pixi_env)
            env["MODULAR_HOME"] = str(pixi_env / "share" / "max")
            mod.resolve_mojo_env = lambda: (str(pixi_mojo), env)
        out = io.StringIO()
        err = io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            rc = mod.main()
        return rc, out.getvalue(), err.getvalue()

    def test_rejects_fire_extension(self) -> None:
        with tempfile.TemporaryDirectory(prefix="mo_check_selftest_") as tmp:
            repo = Path(tmp)
            (repo / "src").mkdir(parents=True)
            (repo / "src" / "unfmt.🔥").write_text(
                "def   foo( x:Int )->Int:\n  return   x\n", encoding="utf-8"
            )
            rc, _out, err = self._run_check_format(repo)
            self.assertEqual(rc, 1)
            self.assertIn(".🔥", err)
            self.assertIn(".mojo", err)

    def test_broken_symlink_fails_cleanly(self) -> None:
        with tempfile.TemporaryDirectory(prefix="mo_check_selftest_") as tmp:
            repo = Path(tmp)
            (repo / "src").mkdir(parents=True)
            os.symlink(repo / "missing_target.mojo", repo / "src" / "broken.mojo")
            rc, _out, err = self._run_check_format(repo)
            self.assertEqual(rc, 1)
            self.assertIn("broken symlink", err)

    def test_symlink_cycle_and_valid_mojo_pass(self) -> None:
        with tempfile.TemporaryDirectory(prefix="mo_check_selftest_") as tmp:
            repo = Path(tmp)
            (repo / "src").mkdir(parents=True)
            (repo / "src" / "ok.mojo").write_text(
                "def main():\n    pass\n", encoding="utf-8"
            )
            os.symlink(repo / "src", repo / "src" / "loop")
            rc, out, err = self._run_check_format(repo)
            self.assertEqual(rc, 0, msg=err)
            self.assertIn("PASSED (1 file(s) clean)", out)

    def test_unformatted_mojo_fails_with_diff(self) -> None:
        with tempfile.TemporaryDirectory(prefix="mo_check_selftest_") as tmp:
            repo = Path(tmp)
            (repo / "src").mkdir(parents=True)
            (repo / "src" / "bad.mojo").write_text(
                "def   main(  ):\n  pass\n", encoding="utf-8"
            )
            rc, _out, err = self._run_check_format(repo)
            self.assertEqual(rc, 1)
            self.assertIn("Format check FAILED", err)


class LintInvariantsTests(unittest.TestCase):
    def _run_lint(self, fake_repo: Path) -> tuple[int, str, str]:
        mod = _load_module("test_lint_mod", INVARIANTS_DIR / "lint_invariants.py")
        mod.REPO_ROOT = fake_repo
        mod.SRC_DIR = fake_repo / "src"
        mod.CMD_DIR = fake_repo / "cmd"
        mod.TESTS_DIR = fake_repo / "tests"
        mod.INVARIANTS_DIR = fake_repo / "tests" / "invariants"
        out = io.StringIO()
        err = io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            rc = mod.main()
        return rc, out.getvalue(), err.getvalue()

    def test_broken_symlinks_under_src_and_tests_fail_cleanly(self) -> None:
        with tempfile.TemporaryDirectory(prefix="mo_check_selftest_") as tmp:
            repo = Path(tmp)
            _init_git_repo(repo)
            (repo / "src").mkdir()
            (repo / "tests").mkdir()
            os.symlink(repo / "nope1.mojo", repo / "src" / "broken_src.mojo")
            os.symlink(repo / "nope2.mojo", repo / "tests" / "broken_test.mojo")
            rc, _out, err = self._run_lint(repo)
            self.assertEqual(rc, 1)
            self.assertIn("broken symlink", err)
            self.assertIn("broken_src.mojo", err)
            self.assertIn("broken_test.mojo", err)

    def test_symlinked_dir_with_cycle_catches_unknown_type(self) -> None:
        with tempfile.TemporaryDirectory(prefix="mo_check_selftest_") as tmp:
            base = Path(tmp)
            repo = base / "repo"
            outside = base / "outside"
            repo.mkdir()
            outside.mkdir()
            _init_git_repo(repo)
            (repo / "src").mkdir()
            (repo / "tests").mkdir()
            (outside / "hidden.mojo").write_text(
                "comptime X = UnknownType\n", encoding="utf-8"
            )
            os.symlink(outside, repo / "src" / "sym_dir")
            os.symlink(repo / "src", repo / "src" / "cycle")
            rc, _out, err = self._run_lint(repo)
            self.assertEqual(rc, 1)
            self.assertIn("UnknownType", err)

    def test_stub_named_directory_caught(self) -> None:
        with tempfile.TemporaryDirectory(prefix="mo_check_selftest_") as tmp:
            repo = Path(tmp)
            _init_git_repo(repo)
            (repo / "src" / "std_stubs").mkdir(parents=True)
            (repo / "tests").mkdir()
            (repo / "src" / "std_stubs" / "helper.mojo").write_text(
                "def f():\n    pass\n", encoding="utf-8"
            )
            rc, _out, err = self._run_lint(repo)
            self.assertEqual(rc, 1)
            self.assertIn("banned stub-named directory", err)

    def test_untracked_native_binary_caught_outside_bin_build(self) -> None:
        with tempfile.TemporaryDirectory(prefix="mo_check_selftest_") as tmp:
            repo = Path(tmp)
            _init_git_repo(repo)
            (repo / "src").mkdir()
            (repo / "tests").mkdir()
            (repo / "bin").mkdir()
            (repo / "bin" / "allowed_bin").write_bytes(b"\xcf\xfa\xed\xfe\x00\x00")
            (repo / "stray_bin").write_bytes(b"\xcf\xfa\xed\xfe\x00\x00")
            rc, _out, err = self._run_lint(repo)
            self.assertEqual(rc, 1)
            self.assertIn("untracked native binary executable: stray_bin", err)
            self.assertNotIn("allowed_bin", err)

    def test_clean_repo_passes(self) -> None:
        with tempfile.TemporaryDirectory(prefix="mo_check_selftest_") as tmp:
            repo = Path(tmp)
            _init_git_repo(repo)
            (repo / "src").mkdir()
            (repo / "tests").mkdir()
            (repo / "src" / "ok.mojo").write_text("def f():\n    pass\n", encoding="utf-8")
            rc, out, err = self._run_lint(repo)
            self.assertEqual(rc, 0, msg=err)
            self.assertIn("PASSED", out)

    def test_pure_namespace_root_init_rejected(self) -> None:
        with tempfile.TemporaryDirectory(prefix="mo_check_selftest_") as tmp:
            repo = Path(tmp)
            _init_git_repo(repo)
            (repo / "src" / "mo_check").mkdir(parents=True)
            (repo / "tests").mkdir()
            (repo / "src" / "mo_check" / "__init__.mojo").write_text(
                '"""Forbidden root init."""\n', encoding="utf-8"
            )
            rc, _out, err = self._run_lint(repo)
            self.assertEqual(rc, 1)
            self.assertIn("pure-namespace violation", err)

    def test_raw_stdlib_string_matches_caught_and_allowlist_honored(self) -> None:
        with tempfile.TemporaryDirectory(prefix="mo_check_selftest_") as tmp:
            repo = Path(tmp)
            _init_git_repo(repo)
            (repo / "src" / "mo_check" / "ir").mkdir(parents=True)
            (repo / "src" / "mo_check" / "sema").mkdir(parents=True)
            (repo / "src" / "mo_check" / "lifetimes").mkdir(parents=True)
            (repo / "tests").mkdir()
            # Canonical registry in ir/std_symbols.mojo is allowed
            (repo / "src" / "mo_check" / "ir" / "std_symbols.mojo").write_text(
                'def classify(s: String) -> Bool:\n    return s == "TypeList"\n',
                encoding="utf-8",
            )
            # Comments, docstrings, diagnostics, and MLIR wire strings must NOT trigger
            (repo / "src" / "mo_check" / "lifetimes" / "ok.mojo").write_text(
                '"""Docstring mentioning == "TypeList" and case "Origin":."""\n'
                "def ok(s: String, diag: String) -> String:\n"
                '    # comment: if s == "Copyable" or s == "Deinitable":\n'
                '    if s == "lit.ref" or s == "kgen.param.constant":\n'
                '        return "expected \'Int\' or \'Optional\' here"\n'
                '    return String("MutOrigin")\n',
                encoding="utf-8",
            )
            # Synthetic violations in sema/ must ALL be caught (incl. multiline intern)
            (repo / "src" / "mo_check" / "sema" / "bad.mojo").write_text(
                "def bad(nm: String, interner: String) -> Bool:\n"
                '    if nm == "TypeList":\n'
                "        return True\n"
                '    if "SIMD" != nm:\n'
                "        pass\n"
                "    match nm:\n"
                '        case "Origin":\n'
                "            return True\n"
                "        case _:\n"
                "            pass\n"
                '    _ = interner.lookup("Deinitable")\n'
                "    _ = interner.intern(\n"
                '        "Copyable"\n'
                "    )\n"
                "    return False\n",
                encoding="utf-8",
            )
            rc, _out, err = self._run_lint(repo)
            self.assertEqual(rc, 1)
            self.assertIn("raw stdlib type/trait string match 'TypeList'", err)
            self.assertIn("raw stdlib type/trait string match 'SIMD'", err)
            self.assertIn("raw stdlib type/trait string match 'Origin'", err)
            self.assertIn("raw stdlib type/trait string match 'Deinitable'", err)
            self.assertIn("raw stdlib type/trait string match 'Copyable'", err)
            self.assertNotIn("std_symbols.mojo", err)
            self.assertNotIn("lifetimes/ok.mojo", err)

    def test_real_repo_passes_raw_stdlib_string_lint(self) -> None:
        mod = _load_module("test_lint_real_repo_mod", INVARIANTS_DIR / "lint_invariants.py")
        violations: list[str] = []
        mod.check_no_raw_stdlib_string_matches(violations)
        self.assertEqual(violations, [], msg="\n".join(violations))

    def test_layer_dag_is_acyclic_and_ordered(self) -> None:
        layer_cache = _load_module(
            "test_layer_cache_mod", REPO_ROOT / "tools" / "layer_cache.py"
        )
        dag = layer_cache.discover_layer_dag(REPO_ROOT / "src")
        self.assertTrue(len(dag) > 0, "expected non-empty mo_check layer DAG")
        order = layer_cache.topo_sort_layers(dag)
        self.assertEqual(set(order), set(dag.keys()))
        pos = {layer: idx for idx, layer in enumerate(order)}
        for layer, deps in dag.items():
            for dep in deps:
                self.assertLess(
                    pos[dep],
                    pos[layer],
                    msg=f"layer '{layer}' depends on '{dep}' out of topological order",
                )
        # Verify core architectural layering invariants
        self.assertEqual(dag.get("ir"), [])
        self.assertNotIn("syntax", dag.get("diag", []))
        self.assertNotIn("eval", dag.get("loader", []))
        if "vfs" in dag:
            self.assertNotIn("vfs", dag.get("syntax", []))
            self.assertLess(pos["syntax"], pos["vfs"])
            self.assertLess(pos["vfs"], pos["loader"])
        if "index" in dag:
            self.assertNotIn("lifetimes", dag.get("index", []))
            self.assertNotIn("driver", dag.get("index", []))
            self.assertNotIn("workspace", dag.get("index", []))
            self.assertLess(pos["sema"], pos["index"])
        if "workspace" in dag:
            self.assertNotIn("workspace", dag.get("driver", []))
            self.assertLess(pos["index"], pos["workspace"])
            self.assertLess(pos["lifetimes"], pos["workspace"])
        if "query" in dag:
            self.assertNotIn("cli", dag.get("query", []))
            self.assertNotIn("query", dag.get("cli", []))
            self.assertNotIn("query", dag.get("workspace", []))
            self.assertNotIn("query", dag.get("index", []))
            self.assertLess(pos["index"], pos["query"])
            self.assertLess(pos["workspace"], pos["query"])
        if "lsp" in dag:
            self.assertNotIn("cli", dag.get("lsp", []))
            self.assertNotIn("lsp", dag.get("cli", []))
            self.assertNotIn("lsp", dag.get("query", []))
            self.assertNotIn("lsp", dag.get("workspace", []))
            self.assertNotIn("lsp", dag.get("index", []))
            self.assertLess(pos["query"], pos["lsp"])
            self.assertLess(pos["workspace"], pos["lsp"])
            self.assertEqual(len(dag), 15)


class DifferentialMilestoneTests(unittest.TestCase):
    def test_cli_io_honors_min_milestone(self) -> None:
        bin_path = REPO_ROOT / "bin" / "mo-check"
        if not bin_path.is_file():
            self.skipTest("bin/mo-check not built yet")

        diff_script = REPO_ROOT / "tests" / "differential" / "run_differential.py"
        with tempfile.TemporaryDirectory(prefix="mo_check_selftest_") as tmp:
            tmp_dir = Path(tmp)
            fake_repo = tmp_dir / "repo"
            (fake_repo / "tests" / "differential" / "fixtures" / "positive").mkdir(
                parents=True
            )
            sample = fake_repo / "tests" / "differential" / "fixtures" / "positive" / "ok.mojo"
            sample.write_text("def main():\n    pass\n", encoding="utf-8")

            manifest = {
                "schema_version": 1,
                "fixtures": [],
                "cli_io": [
                    {
                        "id": "cli_future_m1_case",
                        "args": [str(sample)],
                        "mojo_path": None,
                        "min_milestone": "M1",
                        "expect_mojo_exit": None,
                        "expect_mo_check_exit": 1,
                    }
                ],
            }
            manifest_path = fake_repo / "tests" / "differential" / "manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

            mod = _load_module("test_diff_mod", diff_script)
            mod.REPO_ROOT = fake_repo
            mod.MANIFEST_PATH = manifest_path
            pixi_env = REPO_ROOT / ".pixi" / "envs" / "default"
            env = os.environ.copy()
            if (pixi_env / "bin" / "mojo").is_file():
                env["PATH"] = f"{pixi_env / 'bin'}:{env.get('PATH', '')}"
                mod.resolve_mojo_env = lambda: (str(pixi_env / "bin" / "mojo"), env)

            orig_argv = sys.argv
            try:
                sys.argv = ["run_differential.py", "--milestone", "M0", "--bin", str(bin_path)]
                out_m0 = io.StringIO()
                err_m0 = io.StringIO()
                with redirect_stdout(out_m0), redirect_stderr(err_m0):
                    rc_m0 = mod.main()
                self.assertEqual(rc_m0, 0, msg=err_m0.getvalue())
                self.assertIn("DEFERRED cli_future_m1_case (requires M1", out_m0.getvalue())

                sys.argv = ["run_differential.py", "--milestone", "M1", "--bin", str(bin_path)]
                out_m1 = io.StringIO()
                err_m1 = io.StringIO()
                with redirect_stdout(out_m1), redirect_stderr(err_m1):
                    rc_m1 = mod.main()
                self.assertEqual(rc_m1, 1)
                self.assertIn("cli_future_m1_case", err_m1.getvalue())
            finally:
                sys.argv = orig_argv


class BuildCacheTests(unittest.TestCase):
    def test_deleting_source_file_invalidates_stamp_cache(self) -> None:
        build_sh = REPO_ROOT / "tools" / "build.sh"
        layer_cache_py = REPO_ROOT / "tools" / "layer_cache.py"
        with tempfile.TemporaryDirectory(prefix="mo_check_selftest_") as tmp:
            fake_repo = Path(tmp) / "repo"
            (fake_repo / "src" / "mo_check" / "ir").mkdir(parents=True)
            (fake_repo / "cmd").mkdir(parents=True)
            (fake_repo / "tools").mkdir(parents=True)
            shutil.copy2(build_sh, fake_repo / "tools" / "build.sh")
            shutil.copy2(layer_cache_py, fake_repo / "tools" / "layer_cache.py")
            (fake_repo / "src" / "mo_check" / "ir" / "__init__.mojo").write_text(
                '"""Test ir layer."""\n', encoding="utf-8"
            )
            (fake_repo / "src" / "mo_check" / "ir" / "base.mojo").write_text(
                "def answer() -> Int:\n    return 42\n", encoding="utf-8"
            )
            extra = fake_repo / "src" / "mo_check" / "ir" / "extra.mojo"
            extra.write_text("def helper():\n    pass\n", encoding="utf-8")
            (fake_repo / "cmd" / "mo_check_cli.mojo").write_text(
                "from mo_check.ir.base import answer\n\ndef main():\n    _ = answer()\n",
                encoding="utf-8",
            )

            env = os.environ.copy()
            pixi_env = REPO_ROOT / ".pixi" / "envs" / "default"
            if (pixi_env / "bin" / "mojo").is_file():
                env["PATH"] = f"{pixi_env / 'bin'}:{env.get('PATH', '')}"
                env["CONDA_PREFIX"] = str(pixi_env)
                env["MODULAR_HOME"] = str(pixi_env / "share" / "max")

            out_bin = fake_repo / "bin" / "mo-check"
            proc1 = subprocess.run(
                ["bash", str(fake_repo / "tools" / "build.sh"), "--dev"],
                cwd=fake_repo,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc1.returncode, 0, msg=proc1.stderr)
            mtime1 = out_bin.stat().st_mtime_ns

            time.sleep(0.05)
            extra.unlink()
            proc2 = subprocess.run(
                ["bash", str(fake_repo / "tools" / "build.sh"), "--dev"],
                cwd=fake_repo,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc2.returncode, 0, msg=proc2.stderr)
            mtime2 = out_bin.stat().st_mtime_ns
            self.assertGreater(mtime2, mtime1)


if __name__ == "__main__":
    unittest.main()
