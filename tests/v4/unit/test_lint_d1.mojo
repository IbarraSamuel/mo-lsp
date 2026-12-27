"""Unit tests for M4 D1: opt-in lint/diag CLI flags, stability markers,
decorator validation, docstrings, warning policy, max-notes truncation,
modular JSON diagnostic format, and Schema v1 preservation.

Uses package-root imports only (`mo_v4.base`, `mo_v4.cli`, `mo_v4.engine`).
"""

from std.collections import List
from std.os import mkdir, remove, rmdir
from std.os.path import exists, join
from std.sys import argv

from _harness import TestRunner, assert_equal, assert_false, assert_true
from mo_v4.base import DiagFixIt, DiagNote, DiagnosticEngine, Severity, TextSpan
from mo_v4.cli import parse_cli_args, run_cli_with_args
from mo_v4.engine import CheckerConfig, CheckerEngine, FileDiagnostics
from mo_v4.mojoc_base import posix_getpid


def _tmp_dir(tag: String) -> String:
    return String("/tmp/mo_v4_test_d1_", tag, "_", posix_getpid())


def _write_file(path: String, text: String) raises:
    with open(path, "w") as f:
        f.write(text)


def _rm_if_exists(path: String):
    if exists(path):
        try:
            remove(path)
        except:
            pass


def _rmdir_if_exists(path: String):
    if exists(path):
        try:
            rmdir(path)
        except:
            pass


def _make_cfg(
    warn_unstable: Bool = False,
    docstrings: Bool = False,
    ignored: List[String] = List[String](),
) -> CheckerConfig:
    var cfg = CheckerConfig()
    cfg.enable_lints = True
    cfg.check_decorator_syntax = True
    cfg.check_unavailable = True
    cfg.check_deprecated = True
    cfg.check_api_author = True
    cfg.warn_on_unstable_apis = warn_unstable
    cfg.diagnose_missing_doc_strings = docstrings
    cfg.ignored_deprecations = ignored.copy()
    return cfg^


def _check_src(
    mut cfg: CheckerConfig, path: String, source: String
) -> FileDiagnostics:
    var engine = CheckerEngine(cfg.copy())
    var fid = engine.file_id_for_path(path)
    return engine.check_single_file_text(fid, source, UInt64(1), path)


def _has_diag(res: FileDiagnostics, sev: Severity, needle: String) -> Bool:
    var indices = res.diags.ordered_deduplicated_indices()
    for i in range(len(indices)):
        ref d = res.diags.records[indices[i]]
        if d.severity == sev and needle in d.message:
            return True
    return False


def _has_fixit(res: FileDiagnostics, text: String) -> Bool:
    var indices = res.diags.ordered_deduplicated_indices()
    for i in range(len(indices)):
        ref d = res.diags.records[indices[i]]
        for fi in range(len(d.fix_its)):
            if d.fix_its[fi].text == text:
                return True
    return False


def _dump(res: FileDiagnostics) -> String:
    return res.diags.render_human()


def test_deprecated_use_ignore_and_witness() raises:
    var src = String(
        "def new_fn():\n"
        "    pass\n\n"
        "@deprecated(use=new_fn)\n"
        "def old_fn():\n"
        "    pass\n\n"
        "struct S:\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "    def new_m(self):\n"
        "        pass\n"
        "    @deprecated(use=new_m)\n"
        "    def old_m(self):\n"
        "        pass\n\n"
        "trait T:\n"
        "    def req(self):\n"
        "        ...\n\n"
        "struct W(T):\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "    @deprecated(\"witness msg\")\n"
        "    def req(self):\n"
        "        pass\n\n"
        "def caller():\n"
        "    old_fn()\n"
        "    var s = S()\n"
        "    s.old_m()\n"
    )
    var cfg = _make_cfg()
    var res = _check_src(cfg, "/ws/dep.mojo", src)
    assert_true(_has_diag(res, Severity.WARNING, "'old_fn' is deprecated, use 'new_fn' instead"), _dump(res))
    assert_true(_has_diag(res, Severity.WARNING, "'old_m' is deprecated, use 'new_m' instead"), _dump(res))
    assert_true(_has_fixit(res, String("new_fn")), _dump(res))
    assert_true(_has_fixit(res, String("new_m")), _dump(res))
    # Conformance witness declaration itself must NOT warn.
    assert_false(_has_diag(res, Severity.WARNING, "witness msg"), _dump(res))

    # --ignore-deprecated=S.old_m suppresses only S.old_m, not old_fn.
    var ignored = List[String]()
    ignored.append(String("S.old_m"))
    var cfg2 = _make_cfg(ignored=ignored)
    var res2 = _check_src(cfg2, "/ws/dep.mojo", src)
    assert_true(_has_diag(res2, Severity.WARNING, "'old_fn' is deprecated, use 'new_fn' instead"), _dump(res2))
    assert_false(_has_diag(res2, Severity.WARNING, "'old_m' is deprecated"), _dump(res2))

    # Comptime member use= must resolve only inside the enclosing type scope.
    var c_src = String(
        "comptime top_val = 1\n"
        "struct C:\n"
        "    @deprecated(use=top_val)\n"
        "    comptime member = 1\n"
    )
    var c_res = _check_src(cfg, "/ws/cdep.mojo", c_src)
    assert_true(_has_diag(c_res, Severity.ERROR, "cannot reference unknown value 'top_val'"), _dump(c_res))


def test_unavailable_validation_and_witness() raises:
    var src = String(
        "@unavailable(\"not on struct\")\n"
        "struct BadS:\n"
        "    pass\n\n"
        "@unavailable(\"ok ellipsis\")\n"
        "def ok_unavail() -> Int:\n"
        "    ...\n\n"
        "@unavailable(\"bad body\")\n"
        "def bad_unavail() -> Int:\n"
        "    return 42\n\n"
        "trait Fooable:\n"
        "    def foo(self):\n"
        "        ...\n\n"
        "struct BadWitness(Fooable):\n"
        "    def __init__(out self):\n"
        "        pass\n"
        "    @unavailable(\"witness unavail\")\n"
        "    def foo(self):\n"
        "        ...\n\n"
        "@unavailable(\"x\")\n"
        "@deprecated(\"y\")\n"
        "def both():\n"
        "    ...\n"
    )
    var cfg = _make_cfg()
    var res = _check_src(cfg, "/ws/unavail.mojo", src)
    assert_true(_has_diag(res, Severity.ERROR, "@unavailable can only be applied to functions and methods"), _dump(res))
    assert_true(_has_diag(res, Severity.ERROR, "unexpected function body in @unavailable function declaration, use '...'"), _dump(res))
    assert_true(_has_diag(res, Severity.ERROR, "witness unavail"), _dump(res))
    assert_true(_has_diag(res, Severity.ERROR, "@unavailable and @deprecated cannot be used together"), _dump(res))
    assert_false(_has_diag(res, Severity.ERROR, "return expected at end of function"), _dump(res))


def test_stable_decorator_and_magic_fn() raises:
    var src = String(
        "@stable(\"1.0\")\n"
        "def bad_pos():\n"
        "    pass\n\n"
        "@stable(since=\"v1.0\")\n"
        "def bad_ver():\n"
        "    pass\n\n"
        "@stable(recursive=True)\n"
        "def bad_rec():\n"
        "    pass\n\n"
        "def use_magic():\n"
        "    @stable\n"
        "    var x = 1\n"
        "    comptime t = type_of(x)\n"
        "    comptime n = __get_current_function_name()\n"
    )
    var cfg = _make_cfg(warn_unstable=True)
    var res = _check_src(cfg, "/ws/stable.mojo", src)
    assert_true(_has_diag(res, Severity.ERROR, "not a positional argument"), _dump(res))
    assert_true(_has_diag(res, Severity.ERROR, "valid version string"), _dump(res))
    assert_true(_has_diag(res, Severity.ERROR, "only valid on import statements"), _dump(res))
    assert_true(_has_diag(res, Severity.ERROR, "'var' statement in function body does not support decorators"), _dump(res))
    assert_true(_has_diag(res, Severity.WARNING, "use of unstable function '__get_current_function_name'"), _dump(res))
    assert_false(_has_diag(res, Severity.WARNING, "type_of"), _dump(res))


def test_docstrings_comprehensive() raises:
    var src = String(
        "struct NoDoc:\n"
        "    pass\n\n"
        "def bad_doc(x: Int) raises -> Int:\n"
        "    \"\"\"first line\n"
        "    wrapped without period\n\n"
        "        Args:\n"
        "            unknown: desc.\n"
        "    \"\"\"\n"
        "    return x\n\n"
        "def inferred_ok[T: AnyType, //, U: AnyType]():\n"
        "    \"\"\"Summary line.\n\n"
        "    Parameters:\n"
        "        U: Visible parameter.\n"
        "    \"\"\"\n"
        "    pass\n\n"
        "@doc_hidden\n"
        "comptime hidden_alias = 42\n"
    )
    var cfg = _make_cfg(docstrings=True)
    var res = _check_src(cfg, "/ws/pub_mod.mojo", src)
    assert_true(_has_diag(res, Severity.WARNING, "public module 'pub_mod' is missing a doc string"), _dump(res))
    assert_true(_has_diag(res, Severity.WARNING, "public symbol 'NoDoc' is missing a doc string"), _dump(res))
    assert_true(_has_diag(res, Severity.WARNING, "doc string summary should begin with a capital"), _dump(res))
    assert_true(_has_diag(res, Severity.WARNING, "doc string summary should end with a period"), _dump(res))
    assert_true(_has_diag(res, Severity.WARNING, "section tag 'Args' is overindented"), _dump(res))
    assert_true(_has_diag(res, Severity.WARNING, "unknown argument 'unknown'"), _dump(res))
    assert_true(_has_diag(res, Severity.WARNING, "argument 'x' is not documented"), _dump(res))
    assert_true(_has_diag(res, Severity.WARNING, "function has results, but has no 'Returns'"), _dump(res))
    assert_true(_has_diag(res, Severity.WARNING, "function can throw errors, but has no 'Raises'"), _dump(res))
    assert_false(_has_diag(res, Severity.WARNING, "'T' is not documented"), _dump(res))
    assert_false(_has_diag(res, Severity.WARNING, "hidden_alias"), _dump(res))


def test_stable_recursive_scope_and_api_author() raises:
    var root = _tmp_dir("stable_pkg")
    var pkg_dir = join(root, "test_std_mock")
    var main_path = join(root, "user.mojo")
    var init_path = join(pkg_dir, "__init__.mojo")
    try:
        mkdir(root)
    except:
        pass
    try:
        mkdir(pkg_dir)
    except:
        pass
    _write_file(
        init_path,
        String(
            "struct UnstableStruct:\n"
            "    def __init__(out self):\n"
            "        pass\n"
            "    def unstable_method(self) -> Int:\n"
            "        return 1\n\n"
            "@stable\n"
            "trait StableTrait:\n"
            "    @stable\n"
            "    def req(self) -> Int: ...\n\n"
            "trait UnstableTrait:\n"
            "    pass\n\n"
            "@stable\n"
            "trait BadTrait(UnstableTrait):\n"
            "    pass\n\n"
            "@stable\n"
            "struct BadImpl(StableTrait):\n"
            "    def req(self) -> Int:\n"
            "        return 2\n\n"
            "@stable\n"
            "def bad_ret() -> UnstableStruct:\n"
            "    return UnstableStruct()\n"
        ),
    )
    _write_file(
        main_path,
        String(
            "def suppressed():\n"
            "    @stable(recursive=True)\n"
            "    from test_std_mock import UnstableStruct\n"
            "    var x = UnstableStruct()\n"
            "    _ = x.unstable_method()\n\n"
            "def leaks_not():\n"
            "    from test_std_mock import UnstableStruct\n"
            "    var y = UnstableStruct()\n"
            "    _ = y.unstable_method()\n"
        ),
    )

    var args = List[String]()
    args.append(String("-I"))
    args.append(root)
    args.append(String("--warn-on-unstable-apis"))
    args.append(String("--output-format"))
    args.append(String("json"))
    args.append(main_path)
    var out = run_cli_with_args(args)
    assert_true('"schema_version":1' in out.stdout_text, out.stdout_text)
    assert_true("use of unstable API 'UnstableStruct'" in out.stdout_text, out.stdout_text)
    assert_true("use of unstable API 'unstable_method'" in out.stdout_text, out.stdout_text)
    assert_true("stable trait 'BadTrait' cannot inherit from unstable trait 'UnstableTrait'" in out.stdout_text, out.stdout_text)
    assert_true("stable function 'bad_ret' returns unstable type 'UnstableStruct'" in out.stdout_text, out.stdout_text)
    assert_true("stable struct 'BadImpl' implements stable trait method 'req' with unstable implementation" in out.stdout_text, out.stdout_text)

    # Verify @stable member in unstable struct/trait reports exact decorator lines (not line 1).
    var decl_diags_path = join(pkg_dir, "declaration_diags.mojo")
    var user2_path = join(root, "user2.mojo")
    _write_file(
        decl_diags_path,
        String(
            "struct UnstableS:\n"
            "    @stable\n"
            "    def m(self):\n"
            "        pass\n\n"
            "trait UnstableT:\n"
            "    @stable\n"
            "    def m(self): ...\n"
        ),
    )
    _write_file(
        user2_path,
        String("from test_std_mock.declaration_diags import *\n"),
    )
    var args2 = List[String]()
    args2.append(String("-I"))
    args2.append(root)
    args2.append(String("--output-format"))
    args2.append(String("json"))
    args2.append(user2_path)
    var out2 = run_cli_with_args(args2)
    assert_true("@stable member cannot be declared in an unstable struct" in out2.stdout_text, out2.stdout_text)
    assert_true('"line":2,' in out2.stdout_text, out2.stdout_text)
    assert_true("@stable member cannot be declared in an unstable trait" in out2.stdout_text, out2.stdout_text)
    assert_true('"line":7,' in out2.stdout_text, out2.stdout_text)

    _rm_if_exists(user2_path)
    _rm_if_exists(decl_diags_path)
    _rm_if_exists(main_path)
    _rm_if_exists(init_path)
    _rmdir_if_exists(pkg_dir)
    _rmdir_if_exists(root)


def test_warning_policy_and_diag_format_and_max_notes() raises:
    var root = _tmp_dir("policy")
    var fpath = join(root, "wp.mojo")
    try:
        mkdir(root)
    except:
        pass
    _write_file(
        fpath,
        String(
            "def new_fn():\n"
            "    pass\n"
            "@deprecated(use=new_fn)\n"
            "def old_fn():\n"
            "    pass\n"
            "def caller():\n"
            "    old_fn()\n"
        ),
    )

    # -Werror promotes warning -> error.
    var a1 = List[String]()
    a1.append(String("--enable-lints"))
    a1.append(String("-Werror"))
    a1.append(fpath)
    var o1 = run_cli_with_args(a1)
    assert_equal(o1.exit_code, 1)
    assert_true("error [W_DEPRECATED]" in o1.stdout_text, o1.stdout_text)

    # -Werror -Wno-error (last wins) keeps warning & exit 0.
    var a2 = List[String]()
    a2.append(String("--enable-lints"))
    a2.append(String("-Werror"))
    a2.append(String("-Wno-error"))
    a2.append(fpath)
    var o2 = run_cli_with_args(a2)
    assert_equal(o2.exit_code, 0)
    assert_true("warning [W_DEPRECATED]" in o2.stdout_text, o2.stdout_text)

    # -Wno-error -Werror (last wins) promotes warning -> error & exit 1.
    var a2b = List[String]()
    a2b.append(String("--enable-lints"))
    a2b.append(String("-Wno-error"))
    a2b.append(String("-Werror"))
    a2b.append(fpath)
    var o2b = run_cli_with_args(a2b)
    assert_equal(o2b.exit_code, 1)
    assert_true("error [W_DEPRECATED]" in o2b.stdout_text, o2b.stdout_text)

    # --disable-warnings suppresses warning even with --enable-lints.
    var a3 = List[String]()
    a3.append(String("--enable-lints"))
    a3.append(String("--disable-warnings"))
    a3.append(fpath)
    var o3 = run_cli_with_args(a3)
    assert_equal(o3.exit_code, 0)
    assert_false("old_fn" in o3.stdout_text, o3.stdout_text)

    # --diagnostic-format json emits modular JSON with fixIts.
    var a4 = List[String]()
    a4.append(String("--enable-lints"))
    a4.append(String("--diagnostic-format"))
    a4.append(String("json"))
    a4.append(String("--use-mlir-diagnostics=false"))
    a4.append(fpath)
    var o4 = run_cli_with_args(a4)
    assert_true('"diagnostic":{' in o4.stdout_text, o4.stdout_text)
    assert_true('"fixIts":[{' in o4.stdout_text, o4.stdout_text)
    assert_true('"text":"new_fn"' in o4.stdout_text, o4.stdout_text)

    # --diagnostic-format=json + --use-mlir-diagnostics=true emits incompatibility error.
    var a5 = List[String]()
    a5.append(String("--diagnostic-format=json"))
    a5.append(String("--use-mlir-diagnostics=true"))
    a5.append(fpath)
    var o5 = run_cli_with_args(a5)
    assert_equal(o5.exit_code, 1)
    assert_true(
        "--diagnostic-format=json is incompatible with --use-mlir-diagnostics=true"
        in o5.stdout_text,
        o5.stdout_text,
    )

    # --output-format json preserves Schema v1.
    var a6 = List[String]()
    a6.append(String("--enable-lints"))
    a6.append(String("--output-format"))
    a6.append(String("json"))
    a6.append(fpath)
    var o6 = run_cli_with_args(a6)
    assert_true('"schema_version":1' in o6.stdout_text, o6.stdout_text)
    assert_true('"diagnostics":[' in o6.stdout_text, o6.stdout_text)

    # DiagnosticEngine max-notes truncation across human, v1 JSON, and modular JSON.
    var eng = DiagnosticEngine()
    var notes = List[DiagNote]()
    for i in range(10):
        notes.append(DiagNote(String(t"cand {i}"), TextSpan(fpath, UInt32(0), UInt32(1), UInt32(i + 1), UInt32(1))))
    var fxs = List[DiagFixIt]()
    fxs.append(DiagFixIt(UInt32(1), UInt32(1), UInt32(1), UInt32(4), String("rep")))
    _ = eng.emit_error(String("E_TEST"), String("boom"), TextSpan(fpath, UInt32(0), UInt32(4), UInt32(1), UInt32(1)), notes, False, None, fxs)
    assert_true("8 more notes omitted" in eng.render_human(max_notes_per_diagnostic=2))
    assert_true("8 more notes omitted" in eng.render_json_v1(1, "mo-check", max_notes_per_diagnostic=2))
    assert_true("8 more notes omitted" in eng.render_modular_json(max_notes_per_diagnostic=2))

    # CLI flag parse sanity check.
    var pa = List[String]()
    pa.append(String("--max-notes-per-diagnostic=2"))
    pa.append(fpath)
    var pres = parse_cli_args(pa)
    assert_true(pres.ok)
    assert_equal(pres.config.max_notes_per_diagnostic, 2)

    # UInt64.MAX must fail cleanly with exit_code=2 instead of wrapping to -1.
    var pa_ovf = List[String]()
    pa_ovf.append(String("--max-notes-per-diagnostic=18446744073709551615"))
    pa_ovf.append(fpath)
    var pres_ovf = parse_cli_args(pa_ovf)
    assert_false(pres_ovf.ok)
    assert_equal(pres_ovf.exit_code, 2)

    _rm_if_exists(fpath)
    _rmdir_if_exists(root)


def test_cross_file_declared_here_note_lines() raises:
    var root = _tmp_dir("xfile_notes")
    var mod_path = join(root, "imported_mod.mojo")
    var caller_path = join(root, "caller.mojo")
    try:
        mkdir(root)
    except:
        pass
    _write_file(
        mod_path,
        String(
            "# line 1 license comment\n"
            "# line 2 license comment\n"
            "# line 3 license comment\n"
            "# line 4 license comment\n"
            "# line 5 license comment\n"
            "# line 6 license comment\n"
            "# line 7 license comment\n"
            "# line 8 license comment\n"
            "# line 9 license comment\n"
            "# line 10 license comment\n"
            "\n"
            "@deprecated(\"old reason\")\n"
            "def dep_fn():\n"
            "    pass\n"
            "\n"
            "@unavailable(\"gone reason\")\n"
            "def unavail_fn():\n"
            "    ...\n"
            "\n"
            "def `global`():\n"
            "    pass\n"
            "\n"
            "@deprecated(use=`global`)\n"
            "def dep_bt():\n"
            "    pass\n"
            "\n"
            "struct Holder:\n"
            "    def __init__(out self):\n"
            "        pass\n"
            "    @deprecated(\"old method\")\n"
            "    def old_m(self):\n"
            "        pass\n"
        ),
    )
    _write_file(
        caller_path,
        String(
            "from imported_mod import dep_fn, unavail_fn, dep_bt, Holder\n"
            "\n"
            "def main():\n"
            "    dep_fn()\n"
            "    unavail_fn()\n"
            "    dep_bt()\n"
            "    var h = Holder()\n"
            "    h.old_m()\n"
        ),
    )
    var args = List[String]()
    args.append(String("-I"))
    args.append(root)
    args.append(String("--enable-lints"))
    args.append(caller_path)
    var out = run_cli_with_args(args)
    var txt = out.stdout_text
    assert_true(
        String(mod_path, ":13:1: 'dep_fn' declared here") in txt,
        txt,
    )
    assert_true(
        String(mod_path, ":17:1: 'unavail_fn' declared here") in txt,
        txt,
    )
    assert_true(
        "'dep_bt' is deprecated, use 'global' instead" in txt,
        txt,
    )
    assert_true(
        String(mod_path, ":24:1: 'dep_bt' declared here") in txt,
        txt,
    )
    assert_true(
        String(mod_path, ":31:5: 'old_m' declared here") in txt,
        txt,
    )

    _rm_if_exists(caller_path)
    _rm_if_exists(mod_path)
    _rmdir_if_exists(root)


def main() raises:
    var args = argv()
    var filt = String(args[1]) if len(args) > 1 else String("")
    var runner = TestRunner(String("test_lint_d1"), filt)
    runner.run("deprecated_use_ignore_and_witness", test_deprecated_use_ignore_and_witness)
    runner.run("unavailable_validation_and_witness", test_unavailable_validation_and_witness)
    runner.run("stable_decorator_and_magic_fn", test_stable_decorator_and_magic_fn)
    runner.run("docstrings_comprehensive", test_docstrings_comprehensive)
    runner.run("stable_recursive_scope_and_api_author", test_stable_recursive_scope_and_api_author)
    runner.run("warning_policy_and_diag_format_and_max_notes", test_warning_policy_and_diag_format_and_max_notes)
    runner.run("cross_file_declared_here_note_lines", test_cross_file_declared_here_note_lines)
    runner.finish()
