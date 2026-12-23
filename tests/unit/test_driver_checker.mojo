"""Unit tests for mo_check.driver.checker (CheckerDriver, checksum baseline, search roots, CLI diagnostics)."""

from std.collections import List
from std.os import listdir, makedirs, remove, rmdir
from std.os.path import exists, isdir, join
from _harness import (
    TestRunner,
    assert_equal,
    assert_true,
    parse_filter_arg,
)
from mo_check.cli.main import run_cli_with_args
from mo_check.driver.checker import CheckerConfig, CheckerDriver


def _rm_rf(path: String) raises:
    if not exists(path):
        return
    if isdir(path):
        var items = listdir(path)
        for i in range(len(items)):
            _rm_rf(join(path, items[i]))
        rmdir(path)
    else:
        remove(path)


def _write_text(path: String, content: String) raises:
    with open(path, "w") as fh:
        fh.write(content)


def test_driver_default_std_mojoc_and_real_transitive_file_spans() raises:
    var root = "build/test_tmp_drv_spans"
    _rm_rf(root)
    makedirs(join(root, "mypkg"), exist_ok=True)
    try:
        _write_text(
            join(root, "mypkg", "__init__.mojo"),
            "comptime Cyc1 = Cyc2\ncomptime Cyc2 = Cyc1\n",
        )
        var main_path = join(root, "main.mojo")
        var main_src = String(
            "from std.collections import List\nimport mypkg\n"
        )
        _write_text(main_path, main_src)

        var cfg = CheckerConfig()
        cfg.include_roots.append(root)
        var paths: List[String] = [main_path]
        var srcs: List[String] = [main_src]
        var res = CheckerDriver.check_files(cfg, paths^, srcs^)

        assert_equal(res.exit_code, 1)
        assert_equal(res.error_count, 1)
        assert_true(len(res.file_paths) >= 2)
        var rec = res.diag.records[0].copy()
        assert_equal(rec.code, "recursive-decl-cycle")
        assert_true(rec.span.file.is_valid())
        var err_file = res.file_paths[Int(rec.span.file.raw)]
        assert_true(err_file.endswith("__init__.mojo"))
    finally:
        _rm_rf(root)


def test_driver_cli_import_and_mojoc_diagnostics() raises:
    var root = "build/test_tmp_drv_cli"
    _rm_rf(root)
    makedirs(join(root, "r1", "ns"), exist_ok=True)
    makedirs(join(root, "r2", "ns"), exist_ok=True)
    makedirs(join(root, "sub"), exist_ok=True)
    try:
        # 1. Ambiguous import across -I r1 and -I r2
        _write_text(join(root, "r1", "ns", "item.mojo"), "comptime X = 1\n")
        _write_text(join(root, "r2", "ns", "item.mojo"), "comptime X = 2\n")
        var amb_main = join(root, "amb.mojo")
        _write_text(amb_main, "import ns.item\n")
        var amb_out = run_cli_with_args(
            [
                "-I",
                join(root, "r1"),
                "-I",
                join(root, "r2"),
                "--output-format",
                "json",
                amb_main,
            ]
        )
        assert_equal(amb_out.exit_code, 1)
        assert_true('"code":"import-ambiguous"' in amb_out.stdout_text)
        assert_true("ambiguous import 'item'" in amb_out.stdout_text)

        # 2. Alias warning: exit 0 normally, exit 1 under --warnings-as-errors
        _write_text(join(root, "sub", "shared.mojo"), "comptime S = 1\n")
        var alias_main = join(root, "alias_main.mojo")
        _write_text(alias_main, "import sub.shared\nimport shared\n")
        var alias_ok = run_cli_with_args(
            [
                "-I",
                root,
                "-I",
                join(root, "sub"),
                "--output-format",
                "json",
                alias_main,
            ]
        )
        assert_equal(alias_ok.exit_code, 0)
        assert_true('"code":"import-alias-warning"' in alias_ok.stdout_text)
        assert_true('"warnings":1' in alias_ok.stdout_text)

        var alias_strict = run_cli_with_args(
            [
                "-I",
                root,
                "-I",
                join(root, "sub"),
                "--warnings-as-errors",
                alias_main,
            ]
        )
        assert_equal(alias_strict.exit_code, 1)

        # 3. Missing std.gpu note + relative import top-level
        var err_main = join(root, "err_main.mojo")
        _write_text(
            err_main,
            "from .local import x\nfrom std.gpu import thread_idx\n",
        )
        var err_out = run_cli_with_args(["--output-format", "json", err_main])
        assert_equal(err_out.exit_code, 1)
        assert_true('"code":"import-relative-top-level"' in err_out.stdout_text)
        assert_true('"code":"import-not-found"' in err_out.stdout_text)
        assert_true("from max.gpu" in err_out.stdout_text)

        # 4. --disable-prebuilt-packages ignores invalid .mojoc when .mojo exists
        _write_text(join(root, "r1", "dual.mojoc"), "BADMAGIC")
        _write_text(join(root, "r1", "dual.mojo"), "comptime OK = 1\n")
        var dual_main = join(root, "dual_main.mojo")
        _write_text(dual_main, "import dual\n")
        var fail_mojoc = run_cli_with_args(
            ["-I", join(root, "r1"), "--output-format", "json", dual_main]
        )
        assert_equal(fail_mojoc.exit_code, 1)
        assert_true('"code":"mpkg-invalid-magic"' in fail_mojoc.stdout_text)

        var pass_no_pre = run_cli_with_args(
            [
                "-I",
                join(root, "r1"),
                "--disable-prebuilt-packages",
                dual_main,
            ]
        )
        assert_equal(pass_no_pre.exit_code, 0)
    finally:
        _rm_rf(root)


def test_cli_multi_root_source_dir_unimported_collision_and_relative_climb() raises:
    var root = "build/test_tmp_drv_r2_bugs"
    _rm_rf(root)
    makedirs(join(root, "ws", "ns", "pkg"), exist_ok=True)
    makedirs(join(root, "r1", "ns"), exist_ok=True)
    makedirs(join(root, "r2", "ns"), exist_ok=True)
    try:
        _write_text(join(root, "r1", "ns", "only1.mojo"), "comptime O1 = 1\n")
        _write_text(join(root, "r2", "ns", "only2.mojo"), "comptime O2 = 2\n")
        _write_text(join(root, "ws", "ns", "wsonly.mojo"), "comptime W = 3\n")
        _write_text(join(root, "r1", "ns", "collide.mojo"), "comptime C1 = 1\n")
        _write_text(join(root, "r2", "ns", "collide.mojo"), "comptime C2 = 2\n")

        var use_merge = join(root, "ws", "use_merge.mojo")
        _write_text(
            use_merge, "import ns.only1\nimport ns.only2\nimport ns.wsonly\n"
        )
        var ok_out = run_cli_with_args(
            [
                "-I",
                join(root, "ws"),
                "-I",
                join(root, "r1"),
                "-I",
                join(root, "r2"),
                "--output-format",
                "json",
                use_merge,
            ]
        )
        assert_equal(ok_out.exit_code, 0)
        assert_true('"errors":0' in ok_out.stdout_text)

        var use_collide = join(root, "ws", "use_collide.mojo")
        _write_text(use_collide, "import ns.only1\nimport ns.collide\n")
        var col_out = run_cli_with_args(
            [
                "-I",
                join(root, "ws"),
                "-I",
                join(root, "r1"),
                "-I",
                join(root, "r2"),
                "--output-format",
                "json",
                use_collide,
            ]
        )
        assert_equal(col_out.exit_code, 1)
        assert_true('"errors":1' in col_out.stdout_text)
        assert_true('"code":"import-ambiguous"' in col_out.stdout_text)

        # Caveat #2: climbing dots > 1 out of package into SourceDir namespace
        _write_text(join(root, "ws", "ns", "pkg", "__init__.mojo"), "")
        var rel_sub = join(root, "ws", "ns", "pkg", "sub.mojo")
        _write_text(rel_sub, "from .. import only1\n")
        var rel_out = run_cli_with_args(
            ["-I", join(root, "ws"), "--output-format", "json", rel_sub]
        )
        assert_equal(rel_out.exit_code, 1)
        assert_true('"code":"import-relative-top-level"' in rel_out.stdout_text)
        assert_true(
            "attempted relative import with no known parent package"
            in rel_out.stdout_text
        )
    finally:
        _rm_rf(root)


def run_suite(filter: String = "") raises:
    var runner = TestRunner("test_driver_checker", filter)
    runner.run(
        "test_driver_default_std_mojoc_and_real_transitive_file_spans",
        test_driver_default_std_mojoc_and_real_transitive_file_spans,
    )
    runner.run(
        "test_driver_cli_import_and_mojoc_diagnostics",
        test_driver_cli_import_and_mojoc_diagnostics,
    )
    runner.run(
        "test_cli_multi_root_source_dir_unimported_collision_and_relative_climb",
        test_cli_multi_root_source_dir_unimported_collision_and_relative_climb,
    )
    runner.finish()


def main() raises:
    run_suite(parse_filter_arg())
