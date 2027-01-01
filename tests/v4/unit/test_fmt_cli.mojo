"""Unit tests for the standalone `mo_v4.fmt.cli` (`bin/mo-fmt`) driver."""

from std.collections import List, Optional
from std.ffi import c_int, c_size_t, c_ssize_t, external_call
from std.os import listdir, mkdir, stat
from std.os.path import join
from std.time import perf_counter_ns

from mo_v4.fmt.cli import parse_fmt_cli_args, run_fmt_cli_with_args

from _harness import TestRunner, assert_equal, assert_false, assert_true


def _make_temp_dir(tag: String) raises -> String:
    var base = String("/tmp/mo_fmt_cli_test_", tag, "_", perf_counter_ns())
    mkdir(base)
    return base^


def _write_file(path: String, text: String) raises:
    with open(path, "w") as f:
        f.write(text)


def _read_file(path: String) raises -> String:
    with open(path, "r") as f:
        return f.read()


def _rm_rf(path: String):
    var cmd = String("rm -rf '", path, "'")
    var c = cmd.copy()
    _ = external_call["system", c_int](c.as_c_string_span())
    _ = c.byte_length()


def test_parse_flags_and_errors() raises:
    var h_args = List[String]()
    h_args.append("--help")
    var hr = parse_fmt_cli_args(h_args)
    assert_true(hr.ok)
    assert_true(hr.config.show_help)
    assert_equal(hr.exit_code, 0)

    var ok_args = List[String]()
    ok_args.append("-l100")
    ok_args.append("--quote-style=single")
    ok_args.append("--no-magic-trailing-comma")
    ok_args.append("--check")
    ok_args.append("--diff")
    ok_args.append("foo.mojo")
    var or_res = parse_fmt_cli_args(ok_args)
    assert_true(or_res.ok, or_res.error_message)
    assert_equal(or_res.config.line_length, 100)
    assert_equal(or_res.config.quote_style, String("single"))
    assert_false(or_res.config.magic_trailing_comma)
    assert_true(or_res.config.check_only)
    assert_true(or_res.config.diff_only)
    assert_equal(len(or_res.config.paths), 1)
    assert_equal(or_res.config.paths[0], String("foo.mojo"))

    var sp_args = List[String]()
    sp_args.append("-l")
    sp_args.append("72")
    sp_args.append("--quote-style")
    sp_args.append("preserve")
    sp_args.append("--stdin")
    var spr = parse_fmt_cli_args(sp_args)
    assert_true(spr.ok, spr.error_message)
    assert_equal(spr.config.line_length, 72)
    assert_equal(spr.config.quote_style, String("preserve"))
    assert_true(spr.config.use_stdin)

    # No inputs without --stdin -> exit 2
    var empty_r = parse_fmt_cli_args(List[String]())
    assert_false(empty_r.ok)
    assert_equal(empty_r.exit_code, 2)

    # Unknown flag -> exit 2
    var unk = List[String]()
    unk.append("--bogus")
    unk.append("a.mojo")
    var ur = parse_fmt_cli_args(unk)
    assert_false(ur.ok)
    assert_equal(ur.exit_code, 2)

    # Invalid line-length -> exit 2
    var bad_ll = List[String]()
    bad_ll.append("--line-length=0")
    bad_ll.append("a.mojo")
    var blr = parse_fmt_cli_args(bad_ll)
    assert_false(blr.ok)
    assert_equal(blr.exit_code, 2)

    # Invalid quote-style -> exit 2
    var bad_qs = List[String]()
    bad_qs.append("--quote-style")
    bad_qs.append("backtick")
    bad_qs.append("a.mojo")
    var bqr = parse_fmt_cli_args(bad_qs)
    assert_false(bqr.ok)
    assert_equal(bqr.exit_code, 2)

    # --stdin combined with path -> exit 2
    var both = List[String]()
    both.append("--stdin")
    both.append("a.mojo")
    var br = parse_fmt_cli_args(both)
    assert_false(br.ok)
    assert_equal(br.exit_code, 2)


def test_help_and_stdin_modes() raises:
    var h = List[String]()
    h.append("-h")
    var hout = run_fmt_cli_with_args(h)
    assert_equal(hout.exit_code, 0)
    assert_true("Usage: mo-fmt" in hout.stdout_text)

    var s_args = List[String]()
    s_args.append("--stdin")
    s_args.append("-l")
    s_args.append("80")
    var unfmt = String("def add( a:Int,b:Int )->Int:\n  return  a+b")
    var sout = run_fmt_cli_with_args(s_args, Optional(unfmt))
    assert_equal(sout.exit_code, 0, sout.stderr_text)
    assert_equal(
        sout.stdout_text,
        String("def add(a: Int, b: Int) -> Int:\n    return a + b\n"),
    )

    # --stdin --check unformatted -> rc=1, formatted -> rc=0
    var sc_args = List[String]()
    sc_args.append("--stdin")
    sc_args.append("--check")
    var sc1 = run_fmt_cli_with_args(sc_args, Optional(unfmt))
    assert_equal(sc1.exit_code, 1)
    assert_equal(sc1.stdout_text, String(""))
    var sc0 = run_fmt_cli_with_args(sc_args, Optional(sout.stdout_text))
    assert_equal(sc0.exit_code, 0)

    # --stdin --diff -> unified diff, rc=0
    var sd_args = List[String]()
    sd_args.append("--stdin")
    sd_args.append("--diff")
    var sd = run_fmt_cli_with_args(sd_args, Optional(unfmt))
    assert_equal(sd.exit_code, 0)
    assert_true("--- a/<stdin>" in sd.stdout_text)
    assert_true("+++ b/<stdin>" in sd.stdout_text)
    assert_true("@@ " in sd.stdout_text)

    # --stdin syntax error -> rc=1
    var sb = run_fmt_cli_with_args(s_args, Optional(String("def broken(((:")))
    assert_equal(sb.exit_code, 1)
    assert_true(sb.stderr_text.byte_length() > 0)


def test_file_dir_inplace_check_diff_and_errors() raises:
    var root = _make_temp_dir("dir")
    try:
        var sub = join(root, "pkg")
        mkdir(sub)
        var skipped = join(root, ".git")
        mkdir(skipped)
        var f1 = join(root, "one.mojo")
        var f2 = join(sub, "two.mojo")
        var f_txt = join(root, "notes.txt")
        var f_skip = join(skipped, "ignored.mojo")
        var src1 = String("def one( x:Int )->Int:\n  return  x\n")
        var src2 = String("def two( )->Int:\n  return  1+2")
        var src_skip = String("def skip( x:Int )->Int:\n  return x")
        _write_file(f1, src1)
        _write_file(f2, src2)
        _write_file(f_txt, String("not mojo"))
        _write_file(f_skip, src_skip)

        # --diff does not modify files and prints unified diff
        var d_args = List[String]()
        d_args.append("--diff")
        d_args.append(root)
        var dout = run_fmt_cli_with_args(d_args)
        assert_equal(dout.exit_code, 0, dout.stderr_text)
        assert_true("--- a/" in dout.stdout_text)
        assert_true("+++ b/" in dout.stdout_text)
        assert_false("--- a//" in dout.stdout_text)
        assert_false("+++ b//" in dout.stdout_text)
        assert_equal(_read_file(f1), src1)
        assert_equal(_read_file(f2), src2)

        # --check returns 1 and leaves files untouched
        var c_args = List[String]()
        c_args.append("--check")
        c_args.append(root)
        var cout = run_fmt_cli_with_args(c_args)
        assert_equal(cout.exit_code, 1)
        assert_equal(_read_file(f1), src1)

        # In-place directory formatting formats .mojo files, skips .git and .txt
        var fmt_args = List[String]()
        fmt_args.append("-l")
        fmt_args.append("80")
        fmt_args.append(root)
        var fout = run_fmt_cli_with_args(fmt_args)
        assert_equal(fout.exit_code, 0, fout.stderr_text)
        var after1 = _read_file(f1)
        var after2 = _read_file(f2)
        assert_equal(after1, String("def one(x: Int) -> Int:\n    return x\n"))
        assert_equal(after2, String("def two() -> Int:\n    return 1 + 2\n"))
        assert_equal(_read_file(f_skip), src_skip)
        assert_equal(_read_file(f_txt), String("not mojo"))

        # Re-running --check now returns 0 (idempotent)
        var cout2 = run_fmt_cli_with_args(c_args)
        assert_equal(cout2.exit_code, 0, cout2.stderr_text)

        # Re-running in-place is a no-op
        var fout2 = run_fmt_cli_with_args(fmt_args)
        assert_equal(fout2.exit_code, 0, fout2.stderr_text)
        assert_equal(_read_file(f1), after1)
        assert_equal(_read_file(f2), after2)

        # Syntax error returns 1 and leaves file untouched
        var bad_f = join(root, "bad.mojo")
        var bad_src = String("def broken(((:\n  var x = \n")
        _write_file(bad_f, bad_src)
        var bad_args = List[String]()
        bad_args.append(bad_f)
        var bout = run_fmt_cli_with_args(bad_args)
        assert_equal(bout.exit_code, 1)
        assert_equal(_read_file(bad_f), bad_src)

        # Missing path returns 2
        var miss_args = List[String]()
        miss_args.append(join(root, "does_not_exist.mojo"))
        var mout = run_fmt_cli_with_args(miss_args)
        assert_equal(mout.exit_code, 2)
    finally:
        _rm_rf(root)


def _chmod(path: String, mode: Int) raises:
    var p = path.copy()
    var rc = external_call["chmod", c_int](p.as_c_string_span(), c_int(mode))
    _ = p.byte_length()
    assert_equal(Int(rc), 0)


def _symlink(target: String, link_path: String) raises:
    var t = target.copy()
    var l = link_path.copy()
    var rc = external_call["symlink", c_int](
        t.as_c_string_span(), l.as_c_string_span()
    )
    _ = t.byte_length()
    _ = l.byte_length()
    assert_equal(Int(rc), 0)


def _readlink(path: String) raises -> String:
    var p = path.copy()
    var buf = List[UInt8](length=4096, fill=UInt8(0))
    var n = Int(
        external_call["readlink", c_ssize_t](
            p.as_c_string_span(), buf.unsafe_ptr(), c_size_t(len(buf))
        )
    )
    _ = p.byte_length()
    assert_true(n > 0 and n < len(buf), "readlink must return symlink target")
    var out = String(StringSpan(unsafe_from_utf8=Span(buf)[0:n]))
    _ = len(buf)
    return out^


def _assert_no_tmp_files(dir_path: String) raises:
    var entries = listdir(dir_path)
    for i in range(len(entries)):
        assert_false(
            entries[i].startswith(".mo-fmt.tmp."),
            String("leftover temp file in ", dir_path, ": ", entries[i]),
        )


def test_atomic_inplace_symlink_and_mode() raises:
    var root = _make_temp_dir("atomic")
    try:
        var real_dir = join(root, "real")
        var link_dir = join(root, "links")
        mkdir(real_dir)
        mkdir(link_dir)

        var real_file = join(real_dir, "target.mojo")
        var link_file = join(link_dir, "link.mojo")
        var exec_file = join(real_dir, "exec.mojo")
        var bad_file = join(real_dir, "bad.mojo")

        _write_file(real_file, String("def f( a:Int )->Int:\n  return  a+1"))
        _chmod(real_file, 0o640)
        _symlink(real_file, link_file)

        _write_file(exec_file, String("def g( )->Int:\n  return  2"))
        _chmod(exec_file, 0o755)

        var bad_src = String("def broken(((:\n  return 1\n")
        _write_file(bad_file, bad_src)
        _chmod(bad_file, 0o640)

        var args = List[String]()
        args.append(link_file)
        args.append(exec_file)
        var out = run_fmt_cli_with_args(args)
        assert_equal(out.exit_code, 0, out.stderr_text)

        assert_equal(_readlink(link_file), real_file)
        assert_equal(
            _read_file(real_file),
            String("def f(a: Int) -> Int:\n    return a + 1\n"),
        )
        assert_equal(Int(stat(real_file).st_mode) & 0o7777, 0o640)
        assert_equal(
            _read_file(exec_file), String("def g() -> Int:\n    return 2\n")
        )
        assert_equal(Int(stat(exec_file).st_mode) & 0o7777, 0o755)
        _assert_no_tmp_files(real_dir)
        _assert_no_tmp_files(link_dir)

        var bad_args = List[String]()
        bad_args.append(bad_file)
        var bout = run_fmt_cli_with_args(bad_args)
        assert_equal(bout.exit_code, 1)
        assert_equal(_read_file(bad_file), bad_src)
        assert_equal(Int(stat(bad_file).st_mode) & 0o7777, 0o640)
        _assert_no_tmp_files(real_dir)
    finally:
        _rm_rf(root)


def main() raises:
    var runner = TestRunner("test_fmt_cli")
    runner.run("parse_flags_and_errors", test_parse_flags_and_errors)
    runner.run("help_and_stdin_modes", test_help_and_stdin_modes)
    runner.run(
        "file_dir_inplace_check_diff_and_errors",
        test_file_dir_inplace_check_diff_and_errors,
    )
    runner.run(
        "atomic_inplace_symlink_and_mode",
        test_atomic_inplace_symlink_and_mode,
    )
    runner.finish()
