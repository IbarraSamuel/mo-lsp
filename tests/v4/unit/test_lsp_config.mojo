"""Lightweight unit tests for `workspace_config`, `scheduler`, `mpkg`, and `module_loader` hygiene.

Intentionally does NOT import `mo_v4.lsp.server` so compilation stays fast.
"""

from std.atomic import Atomic
from std.collections import List, Optional
from std.ffi import c_int, external_call
from std.memory import ArcPointer, MutOpaquePointer, Pointer
from std.os import makedirs, remove
from std.os.path import isdir, join, realpath
from std.pathlib import cwd as os_cwd
from std.sys import argv, inlined_assembly
from std.time import perf_counter_ns

from _harness import TestRunner, assert_equal, assert_false, assert_true
from mo_v4.base import CancelToken
from mo_v4.lsp.json import (
    JsonDocument,
    JsonError,
    Mode,
    Result,
    json_get_array,
    json_get_bool,
    json_get_str,
    parse_lsp_json_eager,
    to_json,
)


def _unwrap_ok_eager(
    var res: Result[JsonDocument[Mode.eager, ImmUntrackedOrigin], JsonError],
    msg: String = "",
) raises -> JsonDocument[Mode.eager, ImmUntrackedOrigin]:
    if res.is_ok():
        return res^.unsafe_take_value()
    var err = res^.unsafe_take_error()
    raise Error(String(msg, ": ", String(err)) if msg.byte_length() > 0 else String(err))
from mo_v4.lsp.scheduler import (
    ActiveRequestTable,
    CANCEL_REQUESTED,
    PRIO_INTERACTIVE,
    PRIO_LATENCY,
    PRIO_SEMANTIC,
    PRIO_WORKSPACE,
    PriorityQueue,
    classify_method_priority,
)
from mo_v4.lsp.workspace_config import (
    LspRuntimeSettings,
    _DoctorReport,
    _is_excluded_path,
    _safe_normpath,
    atomic_write_file_unique,
    discover_include_roots_o1,
    discover_mojo_cli_path,
    discover_std_mojoc_path,
    has_tool_mo_lsp_section,
    load_or_build_base_image_at_path,
    load_workspace_config_file,
    load_workspace_config_file_with_error,
    merge_settings_precedence,
    run_doctor,
)
from mo_v4.mojoc_base import posix_getenv
from mo_v4.mojoc_base.mpkg import (
    find_default_std_mojoc_path,
    find_std_mojoc_in_roots,
    safe_normpath,
)
from mo_v4.resolve import list_module_files_impl
from mo_v4.vfs import InMemoryFileSystem, OsFileSystem, VfsStore
from perno import ComputePool
from perno.spi import WorkerHandle, compute_pool_config


def _make_temp_dir(tag: String) raises -> String:
    var p = String("/tmp/mo_lsp_cfg_test_", tag, "_", perf_counter_ns())
    makedirs(p, exist_ok=True)
    return p^


def _write_file(path: String, content: String) raises:
    with open(path, "w") as f:
        f.write(content)


def _chmod_exec(path: String) raises:
    var p = path.copy()
    var rc = external_call["chmod", c_int](p.as_c_string_span(), c_int(0o755))
    _ = p.byte_length()
    assert_equal(Int(rc), 0)


def _rm_rf(path: String):
    var cmd = String("rm -rf '", path, "'")
    var c = cmd.copy()
    _ = external_call["system", c_int](c.as_c_string_span())
    _ = c.byte_length()


def _write_bytes_file(path: String, data: List[UInt8]) raises:
    with open(path, "w") as f:
        f.write_bytes(Span(data))


def _chdir(path: String) -> Int:
    var p = path.copy()
    var rc = external_call["chdir", c_int](p.as_c_string_span())
    _ = p.byte_length()
    return Int(rc)


def _setenv(name: String, val: String) -> Int:
    var n = name.copy()
    var v = val.copy()
    var rc = external_call["setenv", c_int](
        n.as_c_string_span(), v.as_c_string_span(), c_int(1)
    )
    _ = n.byte_length()
    _ = v.byte_length()
    return Int(rc)


def _unsetenv(name: String) -> Int:
    var n = name.copy()
    var rc = external_call["unsetenv", c_int](n.as_c_string_span())
    _ = n.byte_length()
    return Int(rc)


def _rmdir(path: String) -> Int:
    var p = path.copy()
    var rc = external_call["rmdir", c_int](p.as_c_string_span())
    _ = p.byte_length()
    return Int(rc)


def test_settings_json_parsing_and_wrappers() raises:
    var raw = String(
        '{"mo-lsp":{'
        '"includePaths":["src","lib"],'
        '"excludePaths":["build"],'
        '"mojoPath":"/opt/mojo",'
        '"stdMojocPath":"/opt/std.mojoc",'
        '"maxWorkspaceFiles":-5,'
        '"inlayHints":{"enabled":false,"ownershipHints":false,"multilineCalls":false},'
        '"completion.postfix":false,'
        '"completion.maxAutoImportItems":12,'
        '"diagnostics":{"unusedWarnings":false,"debounceMs":120},'
        '"formatting":{"tabSize":0,"insertSpaces":false,"lineLength":100,"quoteStyle":"single","magicTrailingComma":false,"backend":"auto"},'
        '"codeLens":{"runMain":false,"runTests":true}'
        "}}"
    )
    var pdoc = _unwrap_ok_eager(parse_lsp_json_eager(raw))
    var st = LspRuntimeSettings()
    assert_equal(st.formatting.line_length, 80)
    assert_equal(st.formatting.quote_style, String("double"))
    assert_true(st.formatting.magic_trailing_comma)
    assert_equal(st.formatting.backend, String("builtin"))
    st.apply_from_json(pdoc.root())
    assert_equal(len(st.include_paths), 2)
    assert_equal(st.include_paths[0], String("src"))
    assert_equal(st.exclude_paths[0], String("build"))
    assert_equal(st.mojo_path, String("/opt/mojo"))
    assert_equal(st.std_mojoc_path, String("/opt/std.mojoc"))
    assert_equal(st.max_workspace_files, 0)
    assert_false(st.inlay_hints.enabled)
    assert_false(st.inlay_hints.ownership_hints)
    assert_false(st.inlay_hints.multiline_calls)
    assert_true(st.inlay_hints.parameter_names)
    assert_false(st.completion.postfix)
    assert_equal(st.completion.max_auto_import_items, 12)
    assert_false(st.diagnostics.unused_warnings)
    assert_equal(st.diagnostics.debounce_ms, 120)
    assert_equal(st.formatting.tab_size, 4)
    assert_false(st.formatting.insert_spaces)
    assert_equal(st.formatting.line_length, 100)
    assert_equal(st.formatting.quote_style, String("single"))
    assert_false(st.formatting.magic_trailing_comma)
    assert_equal(st.formatting.backend, String("auto"))
    assert_false(st.code_lens.run_main)
    assert_true(st.code_lens.run_tests)

    # Also test `mojo.lsp` wrapper, `moLsp` wrapper, dotted flat string keys,
    # ignoring `lineLength <= 0`, and rejecting invalid enum strings.
    var p2doc = _unwrap_ok_eager(
        parse_lsp_json_eager(
            String(
                '{"mojo":{"lsp":{"inlayHints":{"chainedTypes":false},'
                '"formatting.lineLength":0,'
                '"formatting.quoteStyle":"preserve",'
                '"formatting.backend":"mblack",'
                '"formatting.magicTrailingComma":false}}}'
            )
        )
    )
    var st2 = LspRuntimeSettings()
    st2.apply_from_json(p2doc.root())
    assert_false(st2.inlay_hints.chained_types)
    assert_true(st2.mask.has_ih_chained_types)
    assert_false(st2.mask.has_ih_enabled)
    assert_equal(st2.formatting.line_length, 80)
    assert_equal(st2.formatting.quote_style, String("preserve"))
    assert_equal(st2.formatting.backend, String("mblack"))
    assert_false(st2.formatting.magic_trailing_comma)
    assert_false(st2.mask.has_fmt_line_length)
    assert_true(st2.mask.has_fmt_quote_style)
    assert_true(st2.mask.has_fmt_backend)
    assert_true(st2.mask.has_fmt_magic_trailing_comma)

    var p_bad = _unwrap_ok_eager(
        parse_lsp_json_eager(
            String(
                '{"formatting":{"quoteStyle":"backtick","backend":"unknown"}}'
            )
        )
    )
    var st_bad = LspRuntimeSettings()
    st_bad.apply_from_json(p_bad.root())
    assert_equal(st_bad.formatting.quote_style, String("double"))
    assert_equal(st_bad.formatting.backend, String("builtin"))
    assert_false(st_bad.mask.has_fmt_quote_style)
    assert_false(st_bad.mask.has_fmt_backend)


def test_settings_toml_parsing_and_errors() raises:
    var no_sec = String(
        '[workspace]\nname = "demo"\n[tool.mo-lsp-other]\nfoo = true\n'
    )
    assert_false(has_tool_mo_lsp_section(no_sec))

    var toml = String(
        "[workspace]\n"
        'name = "demo" # [tool.mo-lsp]\n'
        "\n"
        "[tool.mo-lsp]\n"
        "includePaths = [\n"
        '  "src",\n'
        '  "packages", # trailing comment\n'
        "]\n"
        'exclude_paths = ["vendor"]\n'
        'mojoPath = "/usr/local/bin/mojo"\n'
        "maxWorkspaceFiles = 1_024\n"
        "code_lens.references = false\n"
        "\n"
        "[tool.mo-lsp.inlayHints]\n"
        "enabled = false\n"
        "parameterNames = false\n"
        "ownership_hints = false\n"
        "\n"
        "[tool.mo-lsp.completion]\n"
        "snippets = false\n"
        "autoImport = true\n"
        "maxAutoImportItems = 8\n"
        "\n"
        "[tool.mo-lsp.diagnostics]\n"
        "deprecatedWarnings = false\n"
        "debounceMs = 95\n"
        "\n"
        "[tool.mo-lsp.formatting]\n"
        "onType = false\n"
        "tabSize = 2\n"
        "lineLength = 88\n"
        'quoteStyle = "preserve"\n'
        "magic_trailing_comma = false\n"
        'backend = "auto"\n'
        "\n"
        "[dependencies]\n"
        'ignored = "value"\n'
    )
    assert_true(has_tool_mo_lsp_section(toml))
    var st = LspRuntimeSettings()
    var err = st.apply_from_toml(toml)
    assert_false(Bool(err))
    assert_equal(len(st.include_paths), 2)
    assert_equal(st.include_paths[1], String("packages"))
    assert_equal(len(st.exclude_paths), 1)
    assert_equal(st.exclude_paths[0], String("vendor"))
    assert_equal(st.mojo_path, String("/usr/local/bin/mojo"))
    assert_equal(st.max_workspace_files, 1024)
    assert_false(st.inlay_hints.enabled)
    assert_false(st.inlay_hints.parameter_names)
    assert_false(st.inlay_hints.ownership_hints)
    assert_false(st.completion.snippets)
    assert_true(st.completion.auto_import)
    assert_equal(st.completion.max_auto_import_items, 8)
    assert_false(st.diagnostics.deprecated_warnings)
    assert_equal(st.diagnostics.debounce_ms, 95)
    assert_false(st.formatting.on_type)
    assert_equal(st.formatting.tab_size, 2)
    assert_equal(st.formatting.line_length, 88)
    assert_equal(st.formatting.quote_style, String("preserve"))
    assert_false(st.formatting.magic_trailing_comma)
    assert_equal(st.formatting.backend, String("auto"))
    assert_false(st.code_lens.references)

    var bad = String("[tool.mo-lsp]\nmaxWorkspaceFiles = not_an_int\n")
    var bad_st = LspRuntimeSettings()
    assert_true(Bool(bad_st.apply_from_toml(bad)))

    var bad_fmt_str = String("[tool.mo-lsp.formatting]\nlineLength = \"80\"\n")
    var bad_fmt_st = LspRuntimeSettings()
    assert_true(Bool(bad_fmt_st.apply_from_toml(bad_fmt_str)))

    var bad_fmt_int = String("[tool.mo-lsp.formatting]\nbackend = 123\n")
    var bad_fmt_st2 = LspRuntimeSettings()
    assert_true(Bool(bad_fmt_st2.apply_from_toml(bad_fmt_int)))

    var bad_fmt_val = String(
        '[tool.mo-lsp.formatting]\nlineLength = -5\nquoteStyle ='
        ' "invalid"\nbackend = "nope"\n'
    )
    var bad_fmt_st3 = LspRuntimeSettings()
    assert_false(Bool(bad_fmt_st3.apply_from_toml(bad_fmt_val)))
    assert_equal(bad_fmt_st3.formatting.line_length, 80)
    assert_false(bad_fmt_st3.mask.has_fmt_line_length)
    assert_equal(bad_fmt_st3.formatting.quote_style, String("double"))
    assert_equal(bad_fmt_st3.formatting.backend, String("builtin"))


def test_settings_precedence_merge() raises:
    var auto_d = LspRuntimeSettings()
    var cfg = LspRuntimeSettings()
    var init_o = LspRuntimeSettings()
    var dcc = LspRuntimeSettings()
    var cli = LspRuntimeSettings()

    var pcdoc = _unwrap_ok_eager(
        parse_lsp_json_eager(
            String(
                '{"maxWorkspaceFiles":100,"inlayHints":{"enabled":false},'
                '"codeLens":{"runMain":false},'
                '"formatting":{"tabSize":2,"lineLength":96,"quoteStyle":"single","magicTrailingComma":false,"backend":"mblack"}}'
            )
        )
    )
    cfg.apply_from_json(pcdoc.root())
    var pidoc = _unwrap_ok_eager(
        parse_lsp_json_eager(
            String(
                '{"maxWorkspaceFiles":200,"inlayHints":{"enabled":true},'
                '"codeLens":{"runMain":false},"formatting":{"lineLength":120,"backend":"auto"}}'
            )
        )
    )
    init_o.apply_from_json(pidoc.root())
    var pddoc = _unwrap_ok_eager(
        parse_lsp_json_eager(
            String(
                '{"maxWorkspaceFiles":300,"codeLens":{"runMain":true},'
                '"formatting":{"quoteStyle":"preserve"}}'
            )
        )
    )
    dcc.apply_from_json(pddoc.root())
    var pcldoc = _unwrap_ok_eager(
        parse_lsp_json_eager(
            String('{"maxWorkspaceFiles":400,"formatting":{"backend":"builtin"}}')
        )
    )
    cli.apply_from_json(pcldoc.root())

    var merged = merge_settings_precedence(auto_d, cfg, init_o, dcc, cli)
    # CLI wins over didChangeConfiguration over initOptions over configFile over auto.
    assert_equal(merged.max_workspace_files, 400)
    assert_true(merged.code_lens.run_main)
    assert_true(merged.inlay_hints.enabled)
    assert_equal(merged.formatting.tab_size, 2)
    assert_equal(merged.formatting.line_length, 120)
    assert_equal(merged.formatting.quote_style, String("preserve"))
    assert_false(merged.formatting.magic_trailing_comma)
    assert_equal(merged.formatting.backend, String("builtin"))

    # Invalid non-positive `lineLength` in higher-precedence JSON/TOML/`didChangeConfiguration`
    # must not clobber lower-precedence `lineLength: 40` (or default `80`).
    var cfg40 = LspRuntimeSettings()
    var p40 = _unwrap_ok_eager(
        parse_lsp_json_eager(String('{"formatting":{"lineLength":40}}'))
    )
    cfg40.apply_from_json(p40.root())
    var dcc_neg = LspRuntimeSettings()
    var p_neg = _unwrap_ok_eager(
        parse_lsp_json_eager(String('{"formatting":{"lineLength":-5}}'))
    )
    dcc_neg.apply_from_json(p_neg.root())
    assert_equal(dcc_neg.formatting.line_length, 80)
    assert_false(dcc_neg.mask.has_fmt_line_length)
    var merged_keep40 = merge_settings_precedence(
        auto_d, cfg40, LspRuntimeSettings(), dcc_neg, LspRuntimeSettings()
    )
    assert_equal(merged_keep40.formatting.line_length, 40)

    var toml_zero = LspRuntimeSettings()
    assert_false(
        Bool(toml_zero.apply_from_toml("[tool.mo-lsp.formatting]\nlineLength = 0\n"))
    )
    assert_equal(toml_zero.formatting.line_length, 80)
    assert_false(toml_zero.mask.has_fmt_line_length)
    var merged_toml_keep40 = merge_settings_precedence(
        auto_d, cfg40, LspRuntimeSettings(), toml_zero, LspRuntimeSettings()
    )
    assert_equal(merged_toml_keep40.formatting.line_length, 40)


def test_workspace_config_file_loader_priority() raises:
    var root = _make_temp_dir("cfgs")
    try:
        # pixi.toml without [tool.mo-lsp] is ignored.
        _write_file(join(root, "pixi.toml"), String('[workspace]\nname="x"\n'))
        assert_false(Bool(load_workspace_config_file(root)))

        # pyproject.toml with [tool.mo-lsp] loads.
        _write_file(
            join(root, "pyproject.toml"),
            String("[tool.mo-lsp]\nmaxWorkspaceFiles = 11\n"),
        )
        var r1 = load_workspace_config_file(root)
        assert_true(Bool(r1))
        assert_true(r1.value()[0].endswith("pyproject.toml"))
        assert_equal(r1.value()[1].max_workspace_files, 11)

        # pixi.toml with [tool.mo-lsp] beats pyproject.toml.
        _write_file(
            join(root, "pixi.toml"),
            String("[tool.mo-lsp]\nmaxWorkspaceFiles = 22\n"),
        )
        var r2 = load_workspace_config_file(root)
        assert_true(r2.value()[0].endswith("pixi.toml"))
        assert_equal(r2.value()[1].max_workspace_files, 22)

        # .mo-lsp.json beats pixi.toml.
        _write_file(
            join(root, ".mo-lsp.json"), String('{"maxWorkspaceFiles":33}')
        )
        var r3 = load_workspace_config_file(root)
        assert_true(r3.value()[0].endswith(".mo-lsp.json"))
        assert_equal(r3.value()[1].max_workspace_files, 33)

        # mo-lsp.json beats .mo-lsp.json.
        _write_file(
            join(root, "mo-lsp.json"), String('{"maxWorkspaceFiles":44}')
        )
        var r4 = load_workspace_config_file(root)
        assert_true(r4.value()[0].endswith("/mo-lsp.json"))
        assert_equal(r4.value()[1].max_workspace_files, 44)
    finally:
        _rm_rf(root)


def test_discovery_roots_std_mojoc_and_mojo_cli() raises:
    var root = _make_temp_dir("disc")
    try:
        # Build realistic layout.
        makedirs(join(root, "src", "app"), exist_ok=True)
        makedirs(join(root, "packages", "core"), exist_ok=True)
        makedirs(join(root, "third_party", "perno", "perno"), exist_ok=True)
        _write_file(
            join(root, "third_party", "perno", "perno", "__init__.mojo"),
            String(""),
        )
        makedirs(join(root, "third_party", "directpkg"), exist_ok=True)
        _write_file(
            join(root, "third_party", "directpkg", "__init__.mojo"), String("")
        )
        makedirs(
            join(root, "third_party", "srcwrap", "src", "w"), exist_ok=True
        )
        _write_file(
            join(root, "third_party", "srcwrap", "src", "w", "__init__.mojo"),
            String(""),
        )
        makedirs(join(root, "third_party", "ignored_empty"), exist_ok=True)
        makedirs(join(root, ".git"), exist_ok=True)
        makedirs(join(root, "build"), exist_ok=True)
        makedirs(join(root, "node_modules"), exist_ok=True)

        var roots = List[String]()
        roots.append(root.copy())
        var inc = discover_include_roots_o1(roots)
        assert_true(root in inc)
        assert_true(join(root, "src") in inc)
        assert_true(join(root, "packages") in inc)
        assert_true(join(root, "third_party") in inc)
        assert_true(join(root, "third_party", "perno") in inc)
        assert_true(join(root, "third_party", "srcwrap", "src") in inc)
        assert_false(join(root, "third_party", "ignored_empty") in inc)
        assert_false(join(root, ".git") in inc)

        # Exclude paths work.
        var excl = List[String]()
        excl.append(String("packages"))
        excl.append(String("third_party/perno"))
        var inc_excl = discover_include_roots_o1(roots, excl)
        assert_false(join(root, "packages") in inc_excl)
        assert_false(join(root, "third_party", "perno") in inc_excl)
        assert_true(join(root, "src") in inc_excl)

        # find_std_mojoc_in_roots deterministic ordering: magic < pixi non-default < pixi default.
        var m_b = join(root, ".magic", "envs", "b_env", "lib", "mojo")
        var m_a = join(root, ".magic", "envs", "a_env", "lib", "mojo")
        makedirs(m_b, exist_ok=True)
        makedirs(m_a, exist_ok=True)
        _write_file(join(m_b, "std.mojoc"), String("b"))
        _write_file(join(m_a, "std.mojoc"), String("a"))
        assert_equal(
            find_std_mojoc_in_roots(roots).value(), join(m_a, "std.mojoc")
        )

        var p_z = join(root, ".pixi", "envs", "z_env", "lib", "mojo")
        var p_a = join(root, ".pixi", "envs", "a_env", "lib", "mojo")
        makedirs(p_z, exist_ok=True)
        makedirs(p_a, exist_ok=True)
        _write_file(join(p_z, "std.mojoc"), String("pz"))
        _write_file(join(p_a, "std.mojoc"), String("pa"))
        assert_equal(
            find_std_mojoc_in_roots(roots).value(), join(p_a, "std.mojoc")
        )

        var p_def = join(root, ".pixi", "envs", "default", "lib", "mojo")
        makedirs(p_def, exist_ok=True)
        _write_file(join(p_def, "std.mojoc"), String("pd"))
        assert_equal(
            find_std_mojoc_in_roots(roots).value(), join(p_def, "std.mojoc")
        )

        # Fake executable mojo CLI inside .pixi/envs/default/bin/mojo.
        var p_bin = join(root, ".pixi", "envs", "default", "bin")
        makedirs(p_bin, exist_ok=True)
        var mojo_exe = join(p_bin, "mojo")
        _write_file(mojo_exe, String("#!/bin/sh\n"))
        _chmod_exec(mojo_exe)
        assert_equal(discover_mojo_cli_path(roots).value(), mojo_exe)

        # Explicit configured std path overrides env discovery.
        var custom_std = join(root, "custom_std.mojoc")
        _write_file(custom_std, String("custom"))
        assert_equal(
            discover_std_mojoc_path(
                roots, configured_mojo_path="", configured_std_path=custom_std
            ).value(),
            custom_std,
        )

        # load_or_build_base_image_at_path safe edge cases.
        var dis = load_or_build_base_image_at_path(
            custom_std, disable_prebuilt=True
        )
        assert_false(Bool(dis.image))
        assert_equal(dis.error_message, String(""))
        var miss = load_or_build_base_image_at_path(join(root, "nope.mojoc"))
        assert_false(Bool(miss.image))
        assert_true(miss.error_message.byte_length() > 0)
    finally:
        _rm_rf(root)


def test_run_doctor_outputs_and_exit_codes() raises:
    # Missing directory -> unhealthy (exit 1).
    var bad_res = run_doctor(
        workspace_dir=String("/tmp/mo_lsp_definitely_missing_dir_xyz"),
        json_output=True,
    )
    assert_equal(bad_res[0], 1)
    var bad_doc = _unwrap_ok_eager(parse_lsp_json_eager(bad_res[1]), bad_res[1])
    assert_false(json_get_bool(bad_doc.root(), "healthy").value())

    # Current repo root (if std.mojoc available on env/PATH) -> valid JSON & human report.
    var json_res = run_doctor(
        workspace_dir=String("."), json_output=True, compat_upstream=True
    )
    var jdoc = _unwrap_ok_eager(parse_lsp_json_eager(json_res[1]), json_res[1])
    assert_equal(
        json_get_str(jdoc.root(), "capabilityProfile").value(),
        String("compat-upstream"),
    )
    var text_res = run_doctor(workspace_dir=String("."), json_output=False)
    assert_true("mo-lsp doctor" in text_res[1])
    assert_true("capability profile: auto-modern" in text_res[1])
    assert_equal(text_res[0], json_res[0])


def test_scheduler_priorities_and_cancel_all() raises:
    assert_equal(
        classify_method_priority(String("textDocument/onTypeFormatting")),
        PRIO_LATENCY,
    )
    assert_equal(
        classify_method_priority(String("textDocument/linkedEditingRange")),
        PRIO_LATENCY,
    )
    assert_equal(
        classify_method_priority(String("textDocument/prepareCallHierarchy")),
        PRIO_INTERACTIVE,
    )
    assert_equal(
        classify_method_priority(String("callHierarchy/incomingCalls")),
        PRIO_INTERACTIVE,
    )
    assert_equal(
        classify_method_priority(String("callHierarchy/outgoingCalls")),
        PRIO_INTERACTIVE,
    )
    assert_equal(
        classify_method_priority(String("textDocument/prepareTypeHierarchy")),
        PRIO_INTERACTIVE,
    )
    assert_equal(
        classify_method_priority(String("typeHierarchy/supertypes")),
        PRIO_INTERACTIVE,
    )
    assert_equal(
        classify_method_priority(String("typeHierarchy/subtypes")),
        PRIO_INTERACTIVE,
    )
    assert_equal(
        classify_method_priority(String("textDocument/formatting")),
        PRIO_INTERACTIVE,
    )
    assert_equal(
        classify_method_priority(String("textDocument/rangeFormatting")),
        PRIO_INTERACTIVE,
    )
    assert_equal(
        classify_method_priority(String("codeLens/resolve")), PRIO_INTERACTIVE
    )
    assert_equal(
        classify_method_priority(String("inlayHint/resolve")), PRIO_INTERACTIVE
    )
    assert_equal(
        classify_method_priority(String("textDocument/codeLens")), PRIO_SEMANTIC
    )
    assert_equal(
        classify_method_priority(String("textDocument/documentLink")),
        PRIO_SEMANTIC,
    )
    assert_equal(
        classify_method_priority(String("workspace/didChangeWorkspaceFolders")),
        PRIO_WORKSPACE,
    )
    assert_equal(
        classify_method_priority(String("workspace/didChangeConfiguration")),
        PRIO_WORKSPACE,
    )

    var pq = PriorityQueue()
    _ = pq.enqueue(PRIO_LATENCY, String("1"), String("textDocument/completion"))
    _ = pq.enqueue(
        PRIO_WORKSPACE, String("2"), String("workspace/didChangeConfiguration")
    )
    assert_equal(pq.cancel_all(), 2)
    assert_true(pq.dequeue().value().cancelled)
    assert_true(pq.dequeue().value().cancelled)

    var tbl = ActiveRequestTable()
    var wrev = ArcPointer(Atomic[UInt64](UInt64(1)))
    var r1 = tbl.begin_request(
        String("r1"),
        String("file:///a.mojo"),
        PRIO_INTERACTIVE,
        wrev,
        UInt64(1),
    )
    var r2 = tbl.begin_request(
        String("r2"), String("file:///b.mojo"), PRIO_WORKSPACE, wrev, UInt64(1)
    )
    var wh = WorkerHandle.standalone()
    assert_equal(tbl.cancel_all(wh, CANCEL_REQUESTED), 2)
    assert_true(r1[0].is_cancelled())
    assert_true(r2[0].is_cancelled())
    assert_equal(tbl.finish_request(String("r1")), CANCEL_REQUESTED)
    assert_equal(tbl.finish_request(String("r2")), CANCEL_REQUESTED)


def test_module_loader_project_first_truncation() raises:
    var mem = InMemoryFileSystem(working_dir="/ws")
    mem.write_file("/ws/third_party/dep/src/a.mojo", "def a(): pass\n")
    mem.write_file("/ws/vendor/v/b.mojo", "def b(): pass\n")
    mem.write_file("/ws/other/c.mojo", "def c(): pass\n")
    mem.write_file("/ws/src/main.mojo", "def main(): pass\n")
    mem.write_file("/ws/packages/lib.mojo", "def lib(): pass\n")
    mem.write_file("/ws/.git/h.mojo", "def h(): pass\n")
    mem.write_file("/ws/.pixi/p.mojo", "def p(): pass\n")
    mem.write_file("/ws/.magic/m.mojo", "def m(): pass\n")
    mem.write_file("/ws/.cache/c.mojo", "def c(): pass\n")
    mem.write_file("/ws/node_modules/n.mojo", "def n(): pass\n")
    mem.write_file("/ws/__pycache__/py.mojo", "def py(): pass\n")
    mem.write_file("/ws/target/t.mojo", "def t(): pass\n")
    mem.write_file("/ws/build/b.mojo", "def b(): pass\n")
    mem.write_file("/ws/dist/d.mojo", "def d(): pass\n")

    var vfs = VfsStore.in_memory(mem^)
    # Full listing contains only the 5 non-excluded files, sorted.
    var all_files = list_module_files_impl(vfs, "/ws")
    assert_equal(len(all_files), 5)
    for i in range(1, len(all_files)):
        assert_true(all_files[i - 1] < all_files[i])

    # max_files=2 must return priority project dirs (`packages`, `src`) before `other`/`third_party`/`vendor`.
    var top2 = list_module_files_impl(vfs, "/ws", max_files=2)
    assert_equal(len(top2), 2)
    assert_equal(top2[0], String("/ws/packages/lib.mojo"))
    assert_equal(top2[1], String("/ws/src/main.mojo"))

    # max_files=3 adds `other/c.mojo` before `third_party`/`vendor`.
    var top3 = list_module_files_impl(vfs, "/ws", max_files=3)
    assert_equal(len(top3), 3)
    assert_equal(top3[0], String("/ws/other/c.mojo"))
    assert_equal(top3[1], String("/ws/packages/lib.mojo"))
    assert_equal(top3[2], String("/ws/src/main.mojo"))


def _symlink(target: String, link_path: String) raises:
    var t = target.copy()
    var l = link_path.copy()
    var rc = external_call["symlink", c_int](
        t.as_c_string_span(), l.as_c_string_span()
    )
    _ = t.byte_length()
    _ = l.byte_length()
    assert_equal(Int(rc), 0)


def test_atomic_write_unique_concurrency() raises:
    var root = _make_temp_dir("race")
    try:
        var target = join(root, "cache.moimg")
        var payload_len = 512 * 1024
        var pay_a = List[UInt8](length=payload_len, fill=UInt8(0x41))
        var pay_b = List[UInt8](length=payload_len, fill=UInt8(0x42))
        var errs = Atomic[Int64](0)
        var target_p = Pointer(to=target).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var pa_p = Pointer(to=pay_a).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var pb_p = Pointer(to=pay_b).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()
        var err_p = Pointer(to=errs).unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()

        with ComputePool(compute_pool_config(num_threads=4)) as pool:

            def _writer(
                w: Int,
            ) {imm target_p, imm pa_p, imm pb_p, imm err_p,}:
                for step in range(8):
                    var use_a = ((w + step) & 1) == 0
                    try:
                        if use_a:
                            atomic_write_file_unique(target_p[], Span(pa_p[]))
                        else:
                            atomic_write_file_unique(target_p[], Span(pb_p[]))
                    except err:
                        if err_p[].fetch_add[ordering=.relaxed](1) == 0:
                            print("FIRST_RACE_ERR:", err)

            pool.parallel_for(0, 8, _writer)

        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](
            MutOpaquePointer[MutUnsafeUntrackedOrigin](
                unsafe_from_address=Int(target_p)
            )
        )
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](
            MutOpaquePointer[MutUnsafeUntrackedOrigin](
                unsafe_from_address=Int(pa_p)
            )
        )
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](
            MutOpaquePointer[MutUnsafeUntrackedOrigin](
                unsafe_from_address=Int(pb_p)
            )
        )
        inlined_assembly[
            "", NoneType, constraints="r,~{memory}", has_side_effect=True
        ](
            MutOpaquePointer[MutUnsafeUntrackedOrigin](
                unsafe_from_address=Int(err_p)
            )
        )

        assert_equal(Int(errs.load()), 0)
        assert_equal(len(pay_a), payload_len)
        assert_equal(len(pay_b), payload_len)
        assert_equal(Int(pay_a[0]), 0x41)
        assert_equal(Int(pay_b[0]), 0x42)
        var corrupt = 0
        with open(target, "r") as f:
            var got = f.read_bytes()
            assert_equal(len(got), payload_len)
            var first = got[0]
            assert_true(first == UInt8(0x41) or first == UInt8(0x42))
            for i in range(len(got)):
                if got[i] != first:
                    corrupt += 1
                    break
        assert_equal(corrupt, 0)
    finally:
        _rm_rf(root)


def test_toml_regressions() raises:
    # Multi-line triple-quoted basic and literal strings must NOT trigger false positives.
    var ml_basic = String(
        "[project]\n"
        'name = "demo"\n'
        'description = """\n'
        "[tool.mo-lsp]\n"
        "maxWorkspaceFiles = 7\n"
        '"""\n'
    )
    assert_false(has_tool_mo_lsp_section(ml_basic))
    var st_mb = LspRuntimeSettings()
    assert_false(Bool(st_mb.apply_from_toml(ml_basic)))
    assert_equal(st_mb.max_workspace_files, 512)

    var ml_poison = String(
        "[project]\n"
        'description = """\n'
        "[tool.mo-lsp]\n"
        "maxWorkspaceFiles = 7\n"
        "[dependencies]\n"
        '"""\n'
    )
    assert_false(has_tool_mo_lsp_section(ml_poison))
    var st_mp = LspRuntimeSettings()
    assert_false(Bool(st_mp.apply_from_toml(ml_poison)))
    assert_equal(st_mp.max_workspace_files, 512)

    var ml_lit = String(
        "[project]\nnote = '''\n[tool.mo-lsp]\nmaxWorkspaceFiles = 9\n\\'''\n"
    )
    assert_false(has_tool_mo_lsp_section(ml_lit))
    var st_ml = LspRuntimeSettings()
    assert_false(Bool(st_ml.apply_from_toml(ml_lit)))
    assert_equal(st_ml.max_workspace_files, 512)

    # Overflow and invalid TOML integers rejected; valid ints accepted.
    var bad_ints = List[String]()
    bad_ints.append(String("99999999999999999999999"))
    bad_ints.append(String("007"))
    bad_ints.append(String("-01"))
    bad_ints.append(String("_1"))
    bad_ints.append(String("1_"))
    bad_ints.append(String("1__2"))
    for i in range(len(bad_ints)):
        var s = LspRuntimeSettings()
        assert_true(
            Bool(
                s.apply_from_toml(
                    String(
                        "[tool.mo-lsp]\nmaxWorkspaceFiles = ", bad_ints[i], "\n"
                    )
                )
            ),
            bad_ints[i],
        )

    var ok_zero = LspRuntimeSettings()
    assert_false(
        Bool(
            ok_zero.apply_from_toml(
                String("[tool.mo-lsp]\nmaxWorkspaceFiles = 0\n")
            )
        )
    )
    assert_equal(ok_zero.max_workspace_files, 0)

    # Strict array syntax.
    var bad_arrs = List[String]()
    bad_arrs.append(String('["a" "b"]'))
    bad_arrs.append(String('[,,,"a"]'))
    bad_arrs.append(String('["a",,"b"]'))
    bad_arrs.append(String('[\n  "a\nb"\n]'))
    for i in range(len(bad_arrs)):
        var s = LspRuntimeSettings()
        assert_true(
            Bool(
                s.apply_from_toml(
                    String("[tool.mo-lsp]\nincludePaths = ", bad_arrs[i], "\n")
                )
            ),
            bad_arrs[i],
        )

    var ok_arr = LspRuntimeSettings()
    var arr_err = ok_arr.apply_from_toml(
        String(
            "[tool.mo-lsp]\n"
            "includePaths = [\n"
            '  "a", # comment line\n'
            '  "b",\n'
            "]\n"
        )
    )
    assert_false(Bool(arr_err))
    assert_equal(len(ok_arr.include_paths), 2)

    # Quoted headers, whitespace around dots, quoted keys, and error line after comment line.
    var q1 = String('[tool."mo-lsp"]\nmaxWorkspaceFiles = 42\n')
    assert_true(has_tool_mo_lsp_section(q1))
    var st_q1 = LspRuntimeSettings()
    assert_false(Bool(st_q1.apply_from_toml(q1)))
    assert_equal(st_q1.max_workspace_files, 42)

    var q2 = String(
        "[tool.'mo-lsp']\n"
        '"mojoPath" = "/quoted"\n'
        "codeLens . references = false\n"
        '[tool.mo-lsp."inlayHints"]\n'
        "enabled = false\n"
    )
    assert_true(has_tool_mo_lsp_section(q2))
    var st_q2 = LspRuntimeSettings()
    assert_false(Bool(st_q2.apply_from_toml(q2)))
    assert_equal(st_q2.mojo_path, String("/quoted"))
    assert_false(st_q2.code_lens.references)
    assert_false(st_q2.inlay_hints.enabled)

    # Reopening a table already defined by a dotted key is invalid per TOML 1.0/1.1.
    var redef = String(
        "[tool.'mo-lsp']\n"
        "inlayHints . parameterNames = false\n"
        '[tool.mo-lsp."inlayHints"]\n'
        "enabled = false\n"
    )
    var st_redef = LspRuntimeSettings()
    var err_redef = st_redef.apply_from_toml(redef)
    assert_true(Bool(err_redef))
    assert_true("already been defined" in err_redef.value(), err_redef.value())

    # Basic string escapes & unknown/bad unicode escape rejection.
    var st_esc = LspRuntimeSettings()
    var esc_err = st_esc.apply_from_toml(
        String(
            "[tool.mo-lsp]\nmojoPath ="
            ' "\\b\\t\\n\\f\\r\\"\\\\\\u0041\\U0001F525"\n'
        )
    )
    assert_false(Bool(esc_err))
    var expected_esc = String('\x08\t\n\x0c\r"\\A🔥')
    assert_equal(st_esc.mojo_path, expected_esc)

    var bad_escs = List[String]()
    bad_escs.append(String('"a\\qb"'))
    bad_escs.append(String('"\\uD800"'))
    bad_escs.append(String('"\\U00110000"'))
    bad_escs.append(String('"\\u123"'))
    for i in range(len(bad_escs)):
        var s = LspRuntimeSettings()
        assert_true(
            Bool(
                s.apply_from_toml(
                    String("[tool.mo-lsp]\nmojoPath = ", bad_escs[i], "\n")
                )
            ),
            bad_escs[i],
        )

    # Wrong value type for known key returns error.
    var st_wt = LspRuntimeSettings()
    assert_true(
        Bool(
            st_wt.apply_from_toml(
                String('[tool.mo-lsp.inlayHints]\nenabled = "wrong"\n')
            )
        )
    )
    # Line number increments past `#` comment lines inside multi-line arrays.
    var st_ln = LspRuntimeSettings()
    var ln_err = st_ln.apply_from_toml(
        String(
            "[tool.mo-lsp]\n"
            "includePaths = [\n"
            "  # line 3 comment\n"
            '  "a",\n'
            "]\n"
            "maxWorkspaceFiles = bad\n"
        )
    )
    assert_true(Bool(ln_err))
    assert_true("line 6:" in ln_err.value(), ln_err.value())


def test_json_array_settings_wrap_and_exclusions() raises:
    # W3: All-invalid JSON array must NOT wipe lower layer; explicit [] still overrides.
    var base = LspRuntimeSettings()
    var p_base_doc = _unwrap_ok_eager(
        parse_lsp_json_eager(String('{"includePaths":["src","lib"]}'))
    )
    base.apply_from_json(p_base_doc.root())
    var bad_ov = LspRuntimeSettings()
    var p_bad_doc = _unwrap_ok_eager(
        parse_lsp_json_eager(String('{"includePaths":[123,null,{}]}'))
    )
    bad_ov.apply_from_json(p_bad_doc.root())
    assert_false(bad_ov.mask.has_include_paths)
    base.merge_from(bad_ov)
    assert_equal(len(base.include_paths), 2)

    var empty_ov = LspRuntimeSettings()
    var p_empty_doc = _unwrap_ok_eager(
        parse_lsp_json_eager(String('{"includePaths":[]}'))
    )
    empty_ov.apply_from_json(p_empty_doc.root())
    assert_true(empty_ov.mask.has_include_paths)
    base.merge_from(empty_ov)
    assert_equal(len(base.include_paths), 0)

    # W5: Unwrap `"settings"` before `"mo-lsp"`.
    var st_wrap = LspRuntimeSettings()
    var p_wrap_doc = _unwrap_ok_eager(
        parse_lsp_json_eager(
            String('{"settings":{"mo-lsp":{"maxWorkspaceFiles":77}}}')
        )
    )
    st_wrap.apply_from_json(p_wrap_doc.root())
    assert_equal(st_wrap.max_workspace_files, 77)
    assert_true(st_wrap.mask.has_max_workspace_files)

    # W4, W6, W7, W8 on temp directories.
    var tmp = _make_temp_dir("regress")
    try:
        var build_root = join(tmp, "build")
        makedirs(join(build_root, "src"), exist_ok=True)
        makedirs(
            join(build_root, "third_party", "srcwrap", "src", "pkg"),
            exist_ok=True,
        )
        _write_file(
            join(
                build_root,
                "third_party",
                "srcwrap",
                "src",
                "pkg",
                "__init__.mojo",
            ),
            String(""),
        )
        var roots = List[String]()
        roots.append(build_root.copy())

        var ex_build = List[String]()
        ex_build.append(String("build"))
        var inc_b = discover_include_roots_o1(roots, ex_build)
        assert_true(build_root in inc_b)
        assert_true(join(build_root, "src") in inc_b)

        var ex_dot = List[String]()
        ex_dot.append(String("."))
        var inc_dot = discover_include_roots_o1(roots, ex_dot)
        assert_true(build_root in inc_dot)
        assert_true(join(build_root, "src") in inc_dot)

        var ex_src = List[String]()
        ex_src.append(String("src"))
        var inc_src = discover_include_roots_o1(roots, ex_src)
        assert_false(join(build_root, "src") in inc_src)
        assert_true(
            join(build_root, "third_party", "srcwrap", "src") in inc_src
        )

        var ex_abs = List[String]()
        ex_abs.append(build_root.copy())
        assert_equal(len(discover_include_roots_o1(roots, ex_abs)), 0)

        # W7: symlinked root and third_party/dotloop -> . deduplicate via realpath.
        makedirs(join(build_root, "third_party", "directpkg"), exist_ok=True)
        _write_file(
            join(build_root, "third_party", "directpkg", "__init__.mojo"),
            String(""),
        )
        _symlink(String("."), join(build_root, "third_party", "dotloop"))
        var ws_link = join(tmp, "build_link")
        _symlink(build_root, ws_link)
        var dup_roots = List[String]()
        dup_roots.append(build_root.copy())
        dup_roots.append(ws_link.copy())
        var inc_dup = discover_include_roots_o1(dup_roots)
        assert_equal(len(inc_dup), 4)
        assert_false(join(build_root, "third_party", "dotloop") in inc_dup)

        # W6: dir mojoPath prefers <dir>/lib/mojo/std.mojoc over parent decoy.
        var myenv = join(tmp, "grand", "cfg_parent", "myenv")
        var real_std = join(myenv, "lib", "mojo", "std.mojoc")
        var decoy_std = join(tmp, "grand", "lib", "mojo", "std.mojoc")
        makedirs(join(myenv, "lib", "mojo"), exist_ok=True)
        makedirs(join(tmp, "grand", "lib", "mojo"), exist_ok=True)
        _write_file(real_std, String("real"))
        _write_file(decoy_std, String("decoy"))
        assert_equal(
            discover_std_mojoc_path(
                List[String](), configured_mojo_path=myenv
            ).value(),
            real_std,
        )
        # Bare nonexistent command falls through to default discovery
        # (real CWD decoy tests live in test_m1_4_config_regressions).
        var expected_default_std = discover_std_mojoc_path(List[String]())
        var bare_fallback = discover_std_mojoc_path(
            List[String](),
            configured_mojo_path=String("nonexistent_mo_lsp_cli_xyz"),
        )
        assert_equal(
            bare_fallback.or_else(String("")),
            expected_default_std.or_else(String("")),
        )

        # W8: run_doctor surfaces malformed mo-lsp.json and corrupt .moimg cacheError.
        var bad_cfg_ws = join(tmp, "bad_cfg")
        makedirs(bad_cfg_ws, exist_ok=True)
        _write_file(join(bad_cfg_ws, "mo-lsp.json"), String("{bad json"))
        var cfg_chk = load_workspace_config_file_with_error(bad_cfg_ws)
        assert_false(Bool(cfg_chk[0]))
        assert_true(cfg_chk[1].endswith("mo-lsp.json"))
        assert_true(cfg_chk[2].byte_length() > 0)
        var doc_bad = run_doctor(workspace_dir=bad_cfg_ws, json_output=True)
        assert_equal(doc_bad[0], 1)
        var doc_bdoc = _unwrap_ok_eager(parse_lsp_json_eager(doc_bad[1]), doc_bad[1])
        assert_false(json_get_bool(doc_bdoc.root(), "healthy").value())
        assert_true(
            json_get_str(doc_bdoc.root(), "configError").value().byte_length()
            > 0
        )

        # Garbage std.mojoc yields cacheError in JSON output.
        var gar_ws = join(tmp, "gar_ws")
        var gar_std = join(gar_ws, ".pixi", "envs", "default", "lib", "mojo")
        makedirs(gar_std, exist_ok=True)
        _write_file(join(gar_std, "std.mojoc"), String("not an mpkg"))
        var doc_gar = run_doctor(workspace_dir=gar_ws, json_output=True)
        assert_equal(doc_gar[0], 1)
        var doc_gdoc = _unwrap_ok_eager(parse_lsp_json_eager(doc_gar[1]), doc_gar[1])
        assert_true(
            json_get_str(doc_gdoc.root(), "cacheError").value().byte_length()
            > 0
        )
    finally:
        _rm_rf(tmp)


def test_module_loader_symlink_tp_deferred() raises:
    var root = _make_temp_dir("ml_sym")
    try:
        makedirs(join(root, "src"), exist_ok=True)
        makedirs(join(root, "tools"), exist_ok=True)
        makedirs(join(root, "third_party", "dep"), exist_ok=True)
        _write_file(join(root, "src", "app.mojo"), String("def app(): pass\n"))
        _write_file(
            join(root, "tools", "tool.mojo"), String("def tool(): pass\n")
        )
        _write_file(
            join(root, "third_party", "dep", "tp.mojo"),
            String("def tp(): pass\n"),
        )
        _symlink(String("../third_party/dep"), join(root, "src", "link_to_tp"))
        var vfs = VfsStore(OsFileSystem())
        var top2 = list_module_files_impl(
            vfs, root, max_files=2, skip_third_party=False
        )
        assert_equal(len(top2), 2)
        assert_true(top2[0].endswith("/src/app.mojo"), top2[0])
        assert_true(top2[1].endswith("/tools/tool.mojo"), top2[1])
    finally:
        _rm_rf(root)


def test_m1_3_config_and_loader_regressions() raises:
    var tmp = _make_temp_dir("m1_3_reg")
    try:
        # F4: TOML 1.0 `[[array.of.tables]]` after `[tool.mo-lsp]` succeeds; `[[tool.mo-lsp]]` errors.
        var aot_ws = join(tmp, "aot_ws")
        makedirs(aot_ws, exist_ok=True)
        _write_file(
            join(aot_ws, "pyproject.toml"),
            String(
                "[tool.mo-lsp]\n"
                "maxWorkspaceFiles = 128\n\n"
                "[[tool.mypy.overrides]]\n"
                'module = "foo"\n'
                "ignore_missing_imports = true\n"
            ),
        )
        var aot_cfg = load_workspace_config_file_with_error(aot_ws)
        assert_true(Bool(aot_cfg[0]), aot_cfg[2])
        assert_equal(aot_cfg[0].value()[1].max_workspace_files, 128)
        assert_equal(aot_cfg[2], String(""))
        var aot_doc = run_doctor(workspace_dir=aot_ws, json_output=True)
        assert_equal(aot_doc[0], 0, aot_doc[1])

        var bad_aot_toml = String("[[tool.mo-lsp]]\nmaxWorkspaceFiles = 16\n")
        assert_true(has_tool_mo_lsp_section(bad_aot_toml))
        var st_bad_aot = LspRuntimeSettings()
        var err_bad_aot = st_bad_aot.apply_from_toml(bad_aot_toml)
        assert_true(Bool(err_bad_aot))
        assert_true(
            "array of tables" in err_bad_aot.value(), err_bad_aot.value()
        )

        # F5: Directory `configured_mojo_path` lacking std.mojoc does NOT escape to parent decoy.
        var decoy_grand = join(tmp, "decoy_grand")
        var empty_env = join(decoy_grand, "cfg_parent", "myenv_empty")
        makedirs(join(empty_env, "bin"), exist_ok=True)
        var decoy_std = join(decoy_grand, "lib", "mojo", "std.mojoc")
        makedirs(join(decoy_grand, "lib", "mojo"), exist_ok=True)
        _write_file(decoy_std, String("decoy"))
        var fb_ws = join(tmp, "fb_ws")
        var fb_std_dir = join(fb_ws, ".pixi", "envs", "default", "lib", "mojo")
        makedirs(fb_std_dir, exist_ok=True)
        var fb_std = join(fb_std_dir, "std.mojoc")
        _write_file(fb_std, String("fallback"))
        var fb_roots = List[String]()
        fb_roots.append(fb_ws.copy())
        assert_equal(
            discover_std_mojoc_path(
                fb_roots, configured_mojo_path=empty_env
            ).value(),
            fb_std,
        )
        # Bare command name in discover_mojo_cli_path resolves via PATH.
        var sh_cli = discover_mojo_cli_path(
            List[String](), configured_mojo_path=String("sh")
        )
        assert_true(Bool(sh_cli))
        assert_true(sh_cli.value().endswith("/sh"), sh_cli.value())

        # F6: Reject `\u0000`, `\U00000000`, raw `0x00`, and raw `\x07`; keep raw `\t` valid.
        var bad_nul_tomls = List[String]()
        bad_nul_tomls.append(String('[tool.mo-lsp]\nmojoPath = "a\\u0000b"\n'))
        bad_nul_tomls.append(
            String('[tool.mo-lsp]\nmojoPath = "a\\U00000000b"\n')
        )
        bad_nul_tomls.append(String('[tool.mo-lsp]\nmojoPath = "a\x00b"\n'))
        bad_nul_tomls.append(String('[tool.mo-lsp]\nmojoPath = "a\x07b"\n'))
        for i in range(len(bad_nul_tomls)):
            var s = LspRuntimeSettings()
            assert_true(
                Bool(s.apply_from_toml(bad_nul_tomls[i])),
                String("expected TOML error for case ", i),
            )
        var s_tab = LspRuntimeSettings()
        assert_false(
            Bool(
                s_tab.apply_from_toml(
                    String('[tool.mo-lsp]\nmojoPath = "a\tb"\n')
                )
            )
        )
        assert_equal(s_tab.mojo_path, String("a\tb"))

        # F7: `_is_excluded_path` symlink canonicalization preserving W4 invariants.
        var sym_ws = join(tmp, "sym_ws")
        makedirs(join(sym_ws, "build", "pkg"), exist_ok=True)
        makedirs(join(sym_ws, "third_party"), exist_ok=True)
        _write_file(
            join(sym_ws, "build", "pkg", "x.mojo"), String("def x(): pass\n")
        )
        _symlink(
            String("../build/pkg"), join(sym_ws, "third_party", "alias_pkg")
        )
        var exc_build = List[String]()
        exc_build.append(String("build"))
        var sym_roots = List[String]()
        sym_roots.append(sym_ws.copy())
        var inc_sym = discover_include_roots_o1(sym_roots, exc_build)
        assert_equal(len(inc_sym), 1)
        assert_equal(inc_sym[0], sym_ws)

        var ws_build = join(tmp, "build")
        makedirs(join(ws_build, "src"), exist_ok=True)
        makedirs(join(ws_build, "packages"), exist_ok=True)
        makedirs(join(ws_build, "third_party", "pkg", "src"), exist_ok=True)
        _write_file(
            join(ws_build, "third_party", "pkg", "src", "m.mojo"),
            String("def m(): pass\n"),
        )
        var ws_link = join(tmp, "ws_link")
        _symlink(ws_build, ws_link)
        var link_roots = List[String]()
        link_roots.append(ws_link.copy())
        var exc_real_root = List[String]()
        exc_real_root.append(ws_build.copy())
        assert_equal(
            len(discover_include_roots_o1(link_roots, exc_real_root)), 0
        )
        # Root named `build` with excludePaths=["build"] stays included (W4).
        var real_build_roots = List[String]()
        real_build_roots.append(ws_build.copy())
        assert_equal(
            len(discover_include_roots_o1(real_build_roots, exc_build)), 4
        )
        # excludePaths=["src"] excludes <root>/src while keeping third_party/pkg/src (W4).
        var exc_src = List[String]()
        exc_src.append(String("src"))
        var inc_src = discover_include_roots_o1(real_build_roots, exc_src)
        assert_equal(len(inc_src), 3)
        assert_true(join(ws_build, "third_party", "pkg", "src") in inc_src)
        assert_false(join(ws_build, "src") in inc_src)

        # F8: Non-object `mo-lsp.json` root returns explicit config error & run_doctor exit 1.
        var arr_ws = join(tmp, "arr_cfg_ws")
        makedirs(arr_ws, exist_ok=True)
        _write_file(join(arr_ws, "mo-lsp.json"), String("[]"))
        var arr_cfg = load_workspace_config_file_with_error(arr_ws)
        assert_false(Bool(arr_cfg[0]))
        assert_true(arr_cfg[2].byte_length() > 0)
        var arr_doc = run_doctor(workspace_dir=arr_ws, json_output=True)
        assert_equal(arr_doc[0], 1, arr_doc[1])
        var arr_jdoc = _unwrap_ok_eager(parse_lsp_json_eager(arr_doc[1]), arr_doc[1])
        assert_false(json_get_bool(arr_jdoc.root(), "healthy").value())
        assert_true(
            json_get_str(arr_jdoc.root(), "configError").value().byte_length()
            > 0
        )

        # F9: File symlink inside `src/` into `third_party/` is deferred behind first-party files.
        var ml_file = join(tmp, "ml_file_sym")
        makedirs(join(ml_file, "src"), exist_ok=True)
        makedirs(join(ml_file, "tools"), exist_ok=True)
        makedirs(join(ml_file, "third_party", "dep"), exist_ok=True)
        _write_file(
            join(ml_file, "src", "app.mojo"), String("def app(): pass\n")
        )
        _write_file(
            join(ml_file, "tools", "tool.mojo"), String("def tool(): pass\n")
        )
        _write_file(
            join(ml_file, "third_party", "dep", "tp.mojo"),
            String("def tp(): pass\n"),
        )
        _symlink(
            String("../third_party/dep/tp.mojo"),
            join(ml_file, "src", "aa_link_tp.mojo"),
        )
        var vfs = VfsStore(OsFileSystem())
        var top2 = list_module_files_impl(
            vfs, ml_file, max_files=2, skip_third_party=False
        )
        assert_equal(len(top2), 2)
        assert_true(top2[0].endswith("/src/app.mojo"), top2[0])
        assert_true(top2[1].endswith("/tools/tool.mojo"), top2[1])
    finally:
        _rm_rf(tmp)


def test_m1_4_config_regressions() raises:
    var tmp = _make_temp_dir("m1_4_reg")
    var cwd_dir = join(tmp, "cwd")
    var path_env = join(tmp, "path_env")
    var path_bin = join(path_env, "bin")
    var path_std_dir = join(path_env, "lib", "mojo")
    var fb_ws = join(tmp, "fb_ws")
    var fb_bin_dir = join(fb_ws, ".pixi", "envs", "default", "bin")
    var fb_std_dir = join(fb_ws, ".pixi", "envs", "default", "lib", "mojo")
    var empty_env = join(tmp, "empty_env")
    makedirs(cwd_dir, exist_ok=True)
    makedirs(path_bin, exist_ok=True)
    makedirs(path_std_dir, exist_ok=True)
    makedirs(fb_bin_dir, exist_ok=True)
    makedirs(fb_std_dir, exist_ok=True)
    makedirs(empty_env, exist_ok=True)

    var path_mojo = join(path_bin, "mojo")
    var path_custom = join(path_bin, "my_custom_mojo")
    _write_file(path_mojo, String("#!/bin/sh\n"))
    _chmod_exec(path_mojo)
    _write_file(path_custom, String("#!/bin/sh\n"))
    _chmod_exec(path_custom)
    _write_file(join(path_std_dir, "std.mojoc"), String("path-std"))
    var path_std = realpath(join(path_std_dir, "std.mojoc"))

    var fb_mojo = join(fb_bin_dir, "mojo")
    var fb_std = join(fb_std_dir, "std.mojoc")
    _write_file(fb_mojo, String("#!/bin/sh\n"))
    _chmod_exec(fb_mojo)
    _write_file(fb_std, String("fb-std"))
    var fb_roots = List[String]()
    fb_roots.append(fb_ws.copy())

    var orig_cwd = String(os_cwd())
    var orig_path = posix_getenv("PATH")
    var orig_conda = posix_getenv("CONDA_PREFIX")
    try:
        # Isolate CWD, PATH, and CONDA_PREFIX (restored in finally before _rm_rf).
        assert_equal(_chdir(cwd_dir), 0)
        _ = _unsetenv("CONDA_PREFIX")
        assert_equal(_setenv("PATH", path_bin), 0)

        # V2: Real executable CWD decoys must NOT shadow bare PATH/fallback commands.
        var decoy_mojo = join(cwd_dir, "mojo")
        var decoy_missing = join(cwd_dir, "nonexistent_mo_lsp_cli_xyz")
        _write_file(decoy_mojo, String("#!/bin/sh\n"))
        _chmod_exec(decoy_mojo)
        _write_file(decoy_missing, String("#!/bin/sh\n"))
        _chmod_exec(decoy_missing)
        # Also place parent decoy std.mojoc so probing CWD decoy_missing would be caught.
        var tmp_std_dir = join(tmp, "lib", "mojo")
        makedirs(tmp_std_dir, exist_ok=True)
        _write_file(join(tmp_std_dir, "std.mojoc"), String("decoy-std"))

        assert_equal(
            discover_mojo_cli_path(fb_roots, String("mojo")).value(),
            path_mojo,
        )
        assert_equal(
            discover_std_mojoc_path(fb_roots, String("mojo")).value(),
            path_std,
        )
        assert_equal(
            discover_mojo_cli_path(
                fb_roots, String("nonexistent_mo_lsp_cli_xyz")
            ).value(),
            fb_mojo,
        )
        assert_equal(
            discover_std_mojoc_path(
                fb_roots, String("nonexistent_mo_lsp_cli_xyz")
            ).value(),
            fb_std,
        )

        # Explicit relative paths (containing `/`) still probe directly; non-exec rejected (:1925).
        assert_equal(
            discover_mojo_cli_path(fb_roots, String("./mojo")).value(),
            String("./mojo"),
        )
        var cwd_std_dir = join(cwd_dir, "lib", "mojo")
        var cwd_sub_dir = join(cwd_dir, "sub")
        makedirs(cwd_std_dir, exist_ok=True)
        makedirs(cwd_sub_dir, exist_ok=True)
        var cwd_std = join(cwd_std_dir, "std.mojoc")
        _write_file(cwd_std, String("cwd-std"))
        var cwd_std_real = realpath(cwd_std)
        var rel_exec = join(cwd_sub_dir, "exec_mojo")
        var rel_nonexec = join(cwd_sub_dir, "nonexec_mojo")
        _write_file(rel_exec, String("#!/bin/sh\n"))
        _chmod_exec(rel_exec)
        _write_file(rel_nonexec, String("#!/bin/sh\n"))
        assert_equal(
            discover_std_mojoc_path(
                fb_roots, String("./sub/exec_mojo")
            ).value(),
            cwd_std_real,
        )
        assert_equal(
            discover_std_mojoc_path(
                fb_roots, String("./sub/nonexec_mojo")
            ).value(),
            fb_std,
        )

        # N1: Empty CWD dirs (and symlink to empty dir) must NOT skip PATH lookup.
        remove(decoy_mojo)
        makedirs(join(cwd_dir, "mojo"), exist_ok=True)
        makedirs(join(cwd_dir, "my_custom_mojo"), exist_ok=True)
        assert_equal(
            discover_mojo_cli_path(fb_roots, String("mojo")).value(),
            path_mojo,
        )
        assert_equal(
            discover_std_mojoc_path(fb_roots, String("mojo")).value(),
            path_std,
        )
        assert_equal(
            discover_mojo_cli_path(fb_roots, String("my_custom_mojo")).value(),
            path_custom,
        )
        assert_equal(
            discover_std_mojoc_path(fb_roots, String("my_custom_mojo")).value(),
            path_std,
        )
        assert_equal(_rmdir(join(cwd_dir, "mojo")), 0)
        _symlink(empty_env, join(cwd_dir, "mojo"))
        assert_equal(
            discover_mojo_cli_path(fb_roots, String("mojo")).value(),
            path_mojo,
        )
        assert_equal(
            discover_std_mojoc_path(fb_roots, String("mojo")).value(),
            path_std,
        )

        # N2: Reject `\u0000` and raw `0x00` in JSON configs, setters, and direct discovery calls.
        var jnul_ws = join(tmp, "jnul_ws")
        makedirs(jnul_ws, exist_ok=True)
        _write_file(
            join(jnul_ws, "mo-lsp.json"),
            String('{"mojoPath":"', path_mojo, '\\u0000GARBAGE"}'),
        )
        _write_file(
            join(jnul_ws, ".mo-lsp.json"),
            String('{"maxWorkspaceFiles":77}'),
        )
        var jnul_res = load_workspace_config_file_with_error(jnul_ws)
        assert_false(Bool(jnul_res[0]))
        assert_true(jnul_res[1].endswith("mo-lsp.json"), jnul_res[1])
        assert_true(jnul_res[2].byte_length() > 0)
        var jnul_doc = run_doctor(workspace_dir=jnul_ws, json_output=True)
        assert_equal(jnul_doc[0], 1, jnul_doc[1])
        assert_true('"healthy":false' in jnul_doc[1], jnul_doc[1])
        var jnul_jdoc = _unwrap_ok_eager(parse_lsp_json_eager(jnul_doc[1]), jnul_doc[1])
        assert_false(json_get_bool(jnul_jdoc.root(), "healthy").value())
        assert_true(
            json_get_str(jnul_jdoc.root(), "configError").value().byte_length()
            > 0
        )

        var bad_json_cases = List[String]()
        bad_json_cases.append(String('{"stdMojocPath":"a\\u0000b"}'))
        bad_json_cases.append(String('{"includePaths":["src","a\\u0000b"]}'))
        bad_json_cases.append(String('{"inlayHints":{"note":"\\u0000"}}'))
        bad_json_cases.append(String('{"bad\\u0000key":1}'))
        bad_json_cases.append(
            String('{"mojoPath":"a\\u0000b","mojoPath":"/ok"}')
        )
        for i in range(len(bad_json_cases)):
            var cws = join(tmp, String("jnul_case_", i))
            makedirs(cws, exist_ok=True)
            _write_file(join(cws, "mo-lsp.json"), bad_json_cases[i])
            var cr = load_workspace_config_file_with_error(cws)
            assert_false(Bool(cr[0]), bad_json_cases[i])
            assert_true(cr[2].byte_length() > 0, bad_json_cases[i])

        var raw_ws = join(tmp, "jnul_raw_ws")
        makedirs(raw_ws, exist_ok=True)
        var raw_bytes = List[UInt8]()
        var raw_prefix = String('{"mojoPath":"a')
        var raw_suffix = String('b"}')
        for b in raw_prefix.as_bytes():
            raw_bytes.append(b)
        raw_bytes.append(UInt8(0))
        for b in raw_suffix.as_bytes():
            raw_bytes.append(b)
        _write_bytes_file(join(raw_ws, "mo-lsp.json"), raw_bytes)
        var raw_res = load_workspace_config_file_with_error(raw_ws)
        assert_false(Bool(raw_res[0]))
        assert_true(raw_res[2].byte_length() > 0)

        var p_nul_str_doc = _unwrap_ok_eager(parse_lsp_json_eager(
            String('{"mojoPath":"a\\u0000b","stdMojocPath":"c\\u0000d"}')
        ))
        var st_nul_str = LspRuntimeSettings()
        st_nul_str.apply_from_json(p_nul_str_doc.root())
        assert_false(st_nul_str.mask.has_mojo_path)
        assert_false(st_nul_str.mask.has_std_mojoc_path)

        var base_lists = LspRuntimeSettings()
        var p_base_lists_doc = _unwrap_ok_eager(parse_lsp_json_eager(
            String('{"includePaths":["keep_inc"],"excludePaths":["keep_exc"]}')
        ))
        base_lists.apply_from_json(p_base_lists_doc.root())
        var p_nul_lists_doc = _unwrap_ok_eager(parse_lsp_json_eager(
            String(
                '{"includePaths":["src","a\\u0000b"],"excludePaths":["a\\u0000b"]}'
            )
        ))
        var ov_nul_lists = LspRuntimeSettings()
        ov_nul_lists.apply_from_json(p_nul_lists_doc.root())
        assert_false(ov_nul_lists.mask.has_include_paths)
        assert_false(ov_nul_lists.mask.has_exclude_paths)
        base_lists.merge_from(ov_nul_lists)
        assert_equal(len(base_lists.include_paths), 1)
        assert_equal(base_lists.include_paths[0], String("keep_inc"))
        assert_equal(len(base_lists.exclude_paths), 1)
        assert_equal(base_lists.exclude_paths[0], String("keep_exc"))

        var std_with_nul = discover_std_mojoc_path(
            List[String](), configured_std_path=String(fb_std, "\x00GARBAGE")
        )
        assert_equal(std_with_nul.value(), path_std)
        var cli_with_nul = discover_mojo_cli_path(
            List[String](),
            configured_mojo_path=String(fb_mojo, "\x00GARBAGE"),
        )
        assert_equal(cli_with_nul.value(), path_mojo)

        # N3: Explicit exclusion of `third_party/dotloop -> ..` must not treat symlink as root.
        var n3_ws = join(tmp, "n3_ws")
        makedirs(join(n3_ws, "src"), exist_ok=True)
        makedirs(join(n3_ws, "third_party"), exist_ok=True)
        _write_file(join(n3_ws, "__init__.mojo"), String(""))
        _symlink(String(".."), join(n3_ws, "third_party", "dotloop"))
        var n3_roots = List[String]()
        n3_roots.append(n3_ws.copy())

        var ex_dotloop = List[String]()
        ex_dotloop.append(String("dotloop"))
        var inc_dl1 = discover_include_roots_o1(n3_roots, ex_dotloop)
        assert_equal(len(inc_dl1), 2)
        assert_true(n3_ws in inc_dl1)
        assert_true(join(n3_ws, "src") in inc_dl1)
        assert_false(join(n3_ws, "third_party") in inc_dl1)

        var ex_rel_dotloop = List[String]()
        ex_rel_dotloop.append(String("third_party/dotloop"))
        var inc_dl2 = discover_include_roots_o1(n3_roots, ex_rel_dotloop)
        assert_equal(len(inc_dl2), 2)
        assert_true(n3_ws in inc_dl2)
        assert_true(join(n3_ws, "src") in inc_dl2)
        assert_false(join(n3_ws, "third_party") in inc_dl2)

        var n3_link = join(tmp, "n3_ws_link")
        _symlink(n3_ws, n3_link)
        var n3_link_roots = List[String]()
        n3_link_roots.append(n3_link.copy())
        var inc_dl_link = discover_include_roots_o1(
            n3_link_roots, ex_rel_dotloop
        )
        assert_equal(len(inc_dl_link), 2)
        assert_true(n3_link in inc_dl_link)
        assert_true(join(n3_link, "src") in inc_dl_link)
        assert_false(join(n3_link, "third_party") in inc_dl_link)

        var ex_real_ws = List[String]()
        ex_real_ws.append(n3_ws.copy())
        assert_equal(
            len(discover_include_roots_o1(n3_link_roots, ex_real_ws)), 0
        )

        var n3_alias_ws = join(tmp, "n3_alias_ws")
        makedirs(join(n3_alias_ws, "src"), exist_ok=True)
        makedirs(join(n3_alias_ws, "third_party"), exist_ok=True)
        _write_file(join(n3_alias_ws, "__init__.mojo"), String(""))
        _symlink(n3_alias_ws, join(n3_alias_ws, "third_party", "alias_root"))
        var n3_alias_roots = List[String]()
        n3_alias_roots.append(n3_alias_ws.copy())
        var ex_alias = List[String]()
        ex_alias.append(String("alias_root"))
        var inc_alias = discover_include_roots_o1(n3_alias_roots, ex_alias)
        assert_equal(len(inc_alias), 2)
        assert_true(n3_alias_ws in inc_alias)
        assert_true(join(n3_alias_ws, "src") in inc_alias)
        assert_false(join(n3_alias_ws, "third_party") in inc_alias)

        # B-R4-1: Trailing-slash and dot-normalized leaf patterns exclude symlinks.
        var dotloop_variants = List[String]()
        dotloop_variants.append(String("dotloop/"))
        dotloop_variants.append(String("./dotloop"))
        dotloop_variants.append(String("dotloop/."))
        dotloop_variants.append(String("dotloop//"))
        for i in range(len(dotloop_variants)):
            var ex_v = List[String]()
            ex_v.append(dotloop_variants[i].copy())
            var inc_v = discover_include_roots_o1(n3_roots, ex_v)
            assert_equal(len(inc_v), 2, dotloop_variants[i])
            assert_true(n3_ws in inc_v, dotloop_variants[i])
            assert_true(join(n3_ws, "src") in inc_v, dotloop_variants[i])
            assert_false(
                join(n3_ws, "third_party") in inc_v, dotloop_variants[i]
            )

        var ex_dl_slash = List[String]()
        ex_dl_slash.append(String("dotloop/"))
        var inc_dl_link_slash = discover_include_roots_o1(
            n3_link_roots, ex_dl_slash
        )
        assert_equal(len(inc_dl_link_slash), 2)
        assert_true(n3_link in inc_dl_link_slash)
        assert_true(join(n3_link, "src") in inc_dl_link_slash)
        assert_false(join(n3_link, "third_party") in inc_dl_link_slash)

        try:
            assert_equal(_chdir(n3_ws), 0)
            var rel_roots = List[String]()
            rel_roots.append(String("."))
            var inc_rel = discover_include_roots_o1(rel_roots, ex_dl_slash)
            assert_equal(len(inc_rel), 2)
            assert_true(String(".") in inc_rel)
            assert_true(String("src") in inc_rel)
            assert_false(String("third_party") in inc_rel)
        finally:
            assert_equal(_chdir(cwd_dir), 0)

        var alias_variants = List[String]()
        alias_variants.append(String("alias_root/"))
        alias_variants.append(String("./alias_root"))
        for i in range(len(alias_variants)):
            var ex_av = List[String]()
            ex_av.append(alias_variants[i].copy())
            var inc_av = discover_include_roots_o1(n3_alias_roots, ex_av)
            assert_equal(len(inc_av), 2, alias_variants[i])
            assert_true(n3_alias_ws in inc_av, alias_variants[i])
            assert_true(join(n3_alias_ws, "src") in inc_av, alias_variants[i])
            assert_false(
                join(n3_alias_ws, "third_party") in inc_av, alias_variants[i]
            )

        var outside_pkg = join(tmp, "outside_pkg")
        makedirs(outside_pkg, exist_ok=True)
        _write_file(join(outside_pkg, "__init__.mojo"), String(""))
        var n3_ext_ws = join(tmp, "n3_ext_ws")
        makedirs(join(n3_ext_ws, "src"), exist_ok=True)
        makedirs(join(n3_ext_ws, "third_party"), exist_ok=True)
        _write_file(join(n3_ext_ws, "__init__.mojo"), String(""))
        _symlink(outside_pkg, join(n3_ext_ws, "third_party", "alias_ext"))
        var n3_ext_roots = List[String]()
        n3_ext_roots.append(n3_ext_ws.copy())
        var ext_variants = List[String]()
        ext_variants.append(String("alias_ext/"))
        ext_variants.append(String("./alias_ext"))
        for i in range(len(ext_variants)):
            var ex_ev = List[String]()
            ex_ev.append(ext_variants[i].copy())
            var inc_ev = discover_include_roots_o1(n3_ext_roots, ex_ev)
            assert_equal(len(inc_ev), 2, ext_variants[i])
            assert_true(n3_ext_ws in inc_ev, ext_variants[i])
            assert_true(join(n3_ext_ws, "src") in inc_ev, ext_variants[i])
            assert_false(
                join(n3_ext_ws, "third_party") in inc_ev, ext_variants[i]
            )

        # Root named `build` stays included even with trailing-slash `build/`.
        var b_root = join(tmp, "b_wrap", "build")
        makedirs(join(b_root, "src"), exist_ok=True)
        var b_roots = List[String]()
        b_roots.append(b_root.copy())
        var ex_build_slash = List[String]()
        ex_build_slash.append(String("build/"))
        var inc_b = discover_include_roots_o1(b_roots, ex_build_slash)
        assert_equal(len(inc_b), 2)
        assert_true(b_root in inc_b)
        assert_true(join(b_root, "src") in inc_b)
    finally:
        _ = _chdir(orig_cwd)
        if orig_path.byte_length() > 0:
            _ = _setenv("PATH", orig_path)
        else:
            _ = _unsetenv("PATH")
        if orig_conda.byte_length() > 0:
            _ = _setenv("CONDA_PREFIX", orig_conda)
        else:
            _ = _unsetenv("CONDA_PREFIX")
        _rm_rf(tmp)


def test_m1_5_utf8_normpath_and_dslash_root() raises:
    # B-R5-1 / B-R6-1: Direct safe_normpath & _safe_normpath POSIX/UTF-8 coverage.
    assert_equal(safe_normpath(String("🔥/")), String("🔥"))
    assert_equal(safe_normpath(String("/🔥")), String("/🔥"))
    assert_equal(safe_normpath(String("//🔥")), String("//🔥"))
    assert_equal(safe_normpath(String("包/src/..")), String("包"))
    assert_equal(_safe_normpath(String("🔥")), String("🔥"))
    assert_equal(_safe_normpath(String("🔥/")), String("🔥"))
    assert_equal(_safe_normpath(String("é/")), String("é"))
    assert_equal(_safe_normpath(String("包")), String("包"))
    assert_equal(_safe_normpath(String("Ω")), String("Ω"))
    assert_equal(_safe_normpath(String("Д/")), String("Д"))
    assert_equal(_safe_normpath(String("한")), String("한"))
    assert_equal(_safe_normpath(String("🔥.mojo")), String("🔥.mojo"))
    assert_equal(_safe_normpath(String("/🔥")), String("/🔥"))
    assert_equal(_safe_normpath(String("/é")), String("/é"))
    assert_equal(_safe_normpath(String("//🔥")), String("//🔥"))
    assert_equal(_safe_normpath(String("//a/b/../c")), String("//a/c"))
    assert_equal(_safe_normpath(String("///a//b/.")), String("/a/b"))
    assert_equal(_safe_normpath(String("")), String("."))
    assert_equal(_safe_normpath(String(".")), String("."))
    assert_equal(_safe_normpath(String("./")), String("."))
    assert_equal(_safe_normpath(String("..")), String(".."))
    assert_equal(_safe_normpath(String("../..")), String("../.."))
    assert_equal(_safe_normpath(String("/../a")), String("/a"))
    assert_equal(_safe_normpath(String("/..")), String("/"))
    assert_equal(_safe_normpath(String("//")), String("//"))
    assert_equal(_safe_normpath(String("///")), String("/"))
    assert_equal(_safe_normpath(String("////")), String("/"))
    assert_equal(_safe_normpath(String("//.")), String("//"))
    assert_equal(_safe_normpath(String("//..")), String("//"))
    assert_equal(_safe_normpath(String("//../a")), String("//a"))
    assert_equal(_safe_normpath(String("a/b/../..")), String("."))
    assert_equal(_safe_normpath(String("foo/../../bar")), String("../bar"))
    assert_equal(_safe_normpath(String("pkg_🔥/")), String("pkg_🔥"))
    assert_equal(_safe_normpath(String("///🔥")), String("/🔥"))
    assert_equal(_safe_normpath(String("./🔥")), String("🔥"))
    assert_equal(_safe_normpath(String("../🔥")), String("../🔥"))
    assert_equal(_safe_normpath(String("//a/..")), String("//"))
    assert_equal(_safe_normpath(String("../a/..")), String(".."))
    assert_equal(_safe_normpath(String("...")), String("..."))
    assert_equal(_safe_normpath(String("a/..b")), String("a/..b"))
    assert_equal(_safe_normpath(String(" ")), String(" "))
    assert_equal(_safe_normpath(String("  /")), String("  "))

    var orig_cwd = String(os_cwd())
    var tmp = _make_temp_dir("m1_5_utf8_dslash")
    try:
        # B-R5-1: UTF-8 excludePaths, UTF-8 third_party subdir, and relative UTF-8 roots.
        var ws_utf8 = join(tmp, "ws_utf8")
        makedirs(join(ws_utf8, "src"), exist_ok=True)
        makedirs(join(ws_utf8, "third_party", "🔥"), exist_ok=True)
        _write_file(
            join(ws_utf8, "third_party", "🔥", "__init__.mojo"), String("")
        )
        var ws_utf8_roots = List[String]()
        ws_utf8_roots.append(ws_utf8.copy())

        var inc_all = discover_include_roots_o1(ws_utf8_roots, List[String]())
        assert_equal(len(inc_all), 3)
        assert_true(ws_utf8 in inc_all)
        assert_true(join(ws_utf8, "src") in inc_all)
        assert_true(join(ws_utf8, "third_party") in inc_all)

        var ex_fire = List[String]()
        ex_fire.append(String("🔥"))
        var ex_fire_slash = List[String]()
        ex_fire_slash.append(String("🔥/"))
        var ex_e_slash = List[String]()
        ex_e_slash.append(String("é/"))
        var ex_cjk = List[String]()
        ex_cjk.append(String("包"))

        var tp_fire = join(ws_utf8, "third_party", "🔥")
        assert_false(
            _is_excluded_path(join(ws_utf8, "src"), ws_utf8, ex_fire_slash)
        )
        assert_true(_is_excluded_path(tp_fire, ws_utf8, ex_fire))
        assert_true(_is_excluded_path(tp_fire, ws_utf8, ex_fire_slash))
        assert_false(_is_excluded_path(tp_fire, ws_utf8, ex_e_slash))
        assert_false(_is_excluded_path(tp_fire, ws_utf8, ex_cjk))

        var inc_ex_fire = discover_include_roots_o1(ws_utf8_roots, ex_fire)
        assert_equal(len(inc_ex_fire), 2)
        assert_true(ws_utf8 in inc_ex_fire)
        assert_true(join(ws_utf8, "src") in inc_ex_fire)
        assert_false(join(ws_utf8, "third_party") in inc_ex_fire)

        var inc_ex_fire_s = discover_include_roots_o1(
            ws_utf8_roots, ex_fire_slash
        )
        assert_equal(len(inc_ex_fire_s), 2)
        assert_false(join(ws_utf8, "third_party") in inc_ex_fire_s)

        var inc_ex_e = discover_include_roots_o1(ws_utf8_roots, ex_e_slash)
        assert_equal(len(inc_ex_e), 3)
        var inc_ex_cjk = discover_include_roots_o1(ws_utf8_roots, ex_cjk)
        assert_equal(len(inc_ex_cjk), 3)

        # mo-lsp.json with {"excludePaths":["é/","🔥/"]} through discover & run_doctor.
        var ws_both = join(tmp, "ws_both")
        makedirs(join(ws_both, "src"), exist_ok=True)
        makedirs(join(ws_both, "third_party", "🔥"), exist_ok=True)
        makedirs(join(ws_both, "third_party", "é"), exist_ok=True)
        _write_file(
            join(ws_both, "third_party", "🔥", "__init__.mojo"), String("")
        )
        _write_file(
            join(ws_both, "third_party", "é", "__init__.mojo"), String("")
        )
        var cfg_path = join(ws_both, "mo-lsp.json")
        _write_file(cfg_path, String('{"excludePaths":["é/","🔥/"]}'))

        var ex_both = List[String]()
        ex_both.append(String("é/"))
        ex_both.append(String("🔥/"))
        var ws_both_roots = List[String]()
        ws_both_roots.append(ws_both.copy())
        var inc_both = discover_include_roots_o1(ws_both_roots, ex_both)
        assert_equal(len(inc_both), 2)
        assert_true(ws_both in inc_both)
        assert_true(join(ws_both, "src") in inc_both)
        assert_false(join(ws_both, "third_party") in inc_both)

        var doc_res = run_doctor(workspace_dir=ws_both, json_output=True)
        var doc_jdoc = _unwrap_ok_eager(parse_lsp_json_eager(doc_res[1]), doc_res[1])
        assert_false(Bool(json_get_str(doc_jdoc.root(), "configError")))
        assert_equal(
            json_get_str(doc_jdoc.root(), "configFile").value(),
            cfg_path,
        )
        var inc_arr = (
            json_get_array(doc_jdoc.root(), "includeRoots")
            .value()
            .as_array()
            .value()
        )
        var doc_roots = List[String]()
        for elem in inc_arr:
            doc_roots.append(elem.as_string().value())
        assert_equal(len(doc_roots), 2, doc_res[1])
        assert_true(ws_both in doc_roots, doc_res[1])
        assert_true(join(ws_both, "src") in doc_roots, doc_res[1])
        assert_false(join(ws_both, "third_party") in doc_roots, doc_res[1])

        # Relative multibyte UTF-8 roots & non-crashing CLI/config helpers.
        var empty_cwd = join(tmp, "empty_cwd")
        makedirs(empty_cwd, exist_ok=True)
        var rel_fire_roots = List[String]()
        rel_fire_roots.append(String("🔥"))
        var rel_e_roots = List[String]()
        rel_e_roots.append(String("é"))
        try:
            assert_equal(_chdir(empty_cwd), 0)
            assert_equal(
                len(discover_include_roots_o1(rel_fire_roots, List[String]())),
                0,
            )
            assert_equal(
                len(discover_include_roots_o1(rel_e_roots, List[String]())), 0
            )
            _ = discover_mojo_cli_path(rel_fire_roots, String(""))
            var missing_cfg = load_workspace_config_file_with_error(String("🔥"))
            assert_false(Bool(missing_cfg[0]))
            assert_equal(missing_cfg[2], String(""))
        finally:
            assert_equal(_chdir(orig_cwd), 0)

        # Existing relative UTF-8 roots also normalize cleanly without crashing.
        makedirs(join(tmp, "🔥", "src"), exist_ok=True)
        makedirs(join(tmp, "é", "src"), exist_ok=True)
        makedirs(join(tmp, "包"), exist_ok=True)
        makedirs(join(tmp, "Ω"), exist_ok=True)
        try:
            assert_equal(_chdir(tmp), 0)
            var inc_rf = discover_include_roots_o1(
                rel_fire_roots, List[String]()
            )
            assert_equal(len(inc_rf), 2)
            assert_true(String("🔥") in inc_rf)
            assert_true(String("🔥/src") in inc_rf)
            var inc_re = discover_include_roots_o1(rel_e_roots, List[String]())
            assert_equal(len(inc_re), 2)
            assert_true(String("é") in inc_re)
            assert_true(String("é/src") in inc_re)
            var inc_rf_ex = discover_include_roots_o1(
                rel_fire_roots, ex_fire_slash
            )
            assert_equal(len(inc_rf_ex), 2)
            assert_true(String("🔥") in inc_rf_ex)
            assert_true(String("🔥/src") in inc_rf_ex)

            # B-R6-1: find_std_mojoc_in_roots, discover_std_mojoc_path, and run_doctor
            # on existing multibyte UTF-8 dirs and leading-slash UTF-8 paths.
            var utf8_dirs = List[String]()
            utf8_dirs.append(String("🔥"))
            utf8_dirs.append(String("é"))
            utf8_dirs.append(String("包"))
            utf8_dirs.append(String("Ω"))
            utf8_dirs.append(String("🔥/src"))

            for i in range(len(utf8_dirs)):
                var d = utf8_dirs[i]
                var roots_one = List[String]()
                roots_one.append(d.copy())
                assert_false(Bool(find_std_mojoc_in_roots(roots_one)), d)
                _ = discover_std_mojoc_path(roots_one, String(""), String(""))

                var doc_json = run_doctor(workspace_dir=d, json_output=True)
                var doc_jjdoc = _unwrap_ok_eager(parse_lsp_json_eager(doc_json[1]), doc_json[1])
                assert_false(
                    Bool(json_get_str(doc_jjdoc.root(), "configError")),
                    doc_json[1],
                )
                assert_equal(
                    json_get_str(doc_jjdoc.root(), "workspace").value(),
                    d,
                )
                var doc_txt = run_doctor(workspace_dir=d, json_output=False)
                assert_true(doc_txt[1].byte_length() > 0, d)
                assert_true(d in doc_txt[1], doc_txt[1])

            var abs_utf8_roots = List[String]()
            abs_utf8_roots.append(String("/🔥"))
            abs_utf8_roots.append(String("//🔥"))
            for i in range(len(abs_utf8_roots)):
                var ad = abs_utf8_roots[i]
                var aroots = List[String]()
                aroots.append(ad.copy())
                assert_false(Bool(find_std_mojoc_in_roots(aroots)), ad)
                _ = discover_std_mojoc_path(aroots, String(""), String(""))

            for i in range(len(utf8_dirs)):
                var d = utf8_dirs[i]
                var std_dir = join(join(d, ".pixi", "envs"), "default", "lib")
                std_dir = join(std_dir, "mojo")
                makedirs(std_dir, exist_ok=True)
                var std_file = join(std_dir, "std.mojoc")
                _write_file(std_file, String(""))
                var roots_one = List[String]()
                roots_one.append(d.copy())
                var found_mpkg = find_std_mojoc_in_roots(roots_one)
                assert_true(Bool(found_mpkg), d)
                assert_equal(found_mpkg.value(), std_file)
                var roots_slash = List[String]()
                roots_slash.append(String(d, "/"))
                var found_slash = find_std_mojoc_in_roots(roots_slash)
                assert_true(Bool(found_slash), d)
                assert_equal(found_slash.value(), std_file)
                var found_disc = discover_std_mojoc_path(
                    roots_one, String(""), String("")
                )
                assert_true(Bool(found_disc), d)
                assert_equal(found_disc.value(), std_file)
        finally:
            assert_equal(_chdir(orig_cwd), 0)

        # P-R5-1: Exact double-slash POSIX root `//tmp/...` with root-collapsing excludes.
        var ws_dl = join(tmp, "ws_dl")
        makedirs(join(ws_dl, "src"), exist_ok=True)
        makedirs(join(ws_dl, "third_party"), exist_ok=True)
        _write_file(join(ws_dl, "__init__.mojo"), String(""))
        _symlink(String(".."), join(ws_dl, "third_party", "dotloop"))
        assert_true(ws_dl.startswith("/"))
        var dslash_ws = String("/", ws_dl)
        assert_true(dslash_ws.startswith("//"))
        assert_false(dslash_ws.startswith("///"))
        var dslash_roots = List[String]()
        dslash_roots.append(dslash_ws.copy())

        var root_pats = List[String]()
        root_pats.append(String("/"))
        root_pats.append(String("///"))
        root_pats.append(String("/."))
        root_pats.append(String("/tmp/x/../../.."))
        for i in range(len(root_pats)):
            var ex_rp = List[String]()
            ex_rp.append(root_pats[i].copy())
            assert_false(
                _is_excluded_path(
                    dslash_ws, dslash_ws, ex_rp, allow_leaf_match=False
                ),
                root_pats[i],
            )
            assert_false(
                _is_excluded_path(join(dslash_ws, "src"), dslash_ws, ex_rp),
                root_pats[i],
            )
            var inc_ds = discover_include_roots_o1(dslash_roots, ex_rp)
            assert_equal(len(inc_ds), 3, root_pats[i])
            assert_true(dslash_ws in inc_ds, root_pats[i])
            assert_true(join(dslash_ws, "src") in inc_ds, root_pats[i])
            assert_true(join(dslash_ws, "third_party") in inc_ds, root_pats[i])
    finally:
        _ = _chdir(orig_cwd)
        _rm_rf(tmp)


def test_toml_1_1_motoml_features() raises:
    # Inline tables (including TOML 1.1 multiline inline table with trailing comma).
    var inline_toml = String(
        "[tool.mo-lsp]\n"
        "inlayHints = { enabled = false, ownershipHints = false }\n"
        "completion = {\n"
        "  snippets = false,\n"
        "  maxAutoImportItems = 12,\n"
        "}\n"
    )
    assert_true(has_tool_mo_lsp_section(inline_toml))
    var st_in = LspRuntimeSettings()
    var err_in = st_in.apply_from_toml(inline_toml)
    assert_false(Bool(err_in))
    assert_false(st_in.inlay_hints.enabled)
    assert_false(st_in.inlay_hints.ownership_hints)
    assert_true(st_in.inlay_hints.parameter_names)
    assert_false(st_in.completion.snippets)
    assert_equal(st_in.completion.max_auto_import_items, 12)

    # Multiline triple-quoted basic and literal strings as config values.
    var ml_val_toml = String(
        "[tool.mo-lsp]\n"
        'mojoPath = """\n'
        '/opt/mojo"""\n'
        "stdMojocPath = '''\n"
        "/opt/std.mojoc'''\n"
    )
    var st_ml = LspRuntimeSettings()
    assert_false(Bool(st_ml.apply_from_toml(ml_val_toml)))
    assert_equal(st_ml.mojo_path, String("/opt/mojo"))
    assert_equal(st_ml.std_mojoc_path, String("/opt/std.mojoc"))

    # Hex, octal, and binary integer literals.
    var radix_toml = String(
        "[tool.mo-lsp]\n"
        "maxWorkspaceFiles = 0x10\n"
        "[tool.mo-lsp.diagnostics]\n"
        "debounceMs = 0o20\n"
        "[tool.mo-lsp.formatting]\n"
        "tabSize = 0b1010\n"
    )
    var st_rx = LspRuntimeSettings()
    assert_false(Bool(st_rx.apply_from_toml(radix_toml)))
    assert_equal(st_rx.max_workspace_files, 16)
    assert_equal(st_rx.diagnostics.debounce_ms, 16)
    assert_equal(st_rx.formatting.tab_size, 10)

    # TOML 1.1 `\x00` and `\u0000` NUL rejection in keys, values, unknown keys, and array elements.
    var nul_cases = List[String]()
    nul_cases.append(String('[tool.mo-lsp]\nmojoPath = "\\x00"\n'))
    nul_cases.append(String('[tool.mo-lsp]\n"bad\\x00key" = 1\n'))
    nul_cases.append(String('[tool.mo-lsp]\n"bad\\u0000key" = "ok"\n'))
    nul_cases.append(String('[tool.mo-lsp]\nincludePaths = ["ok", "a\\x00b"]\n'))
    nul_cases.append(
        String('[tool.mo-lsp]\nincludePaths = ["ok", "a\\u0000b"]\n')
    )
    nul_cases.append(String('[tool.mo-lsp]\nunknownKey = "a\\x00b"\n'))
    nul_cases.append(String('[tool.mo-lsp."bad\\u0000sec"]\nfoo = 1\n'))
    for i in range(len(nul_cases)):
        var st_nul = LspRuntimeSettings()
        var err_nul = st_nul.apply_from_toml(nul_cases[i])
        assert_true(
            Bool(err_nul), String("expected NUL rejection for case ", i)
        )
        assert_true("NUL" in err_nul.value(), err_nul.value())

    # Reject non-string elements in string arrays.
    var bad_elem_cases = List[String]()
    bad_elem_cases.append(String('[tool.mo-lsp]\nincludePaths = ["src", 123]\n'))
    bad_elem_cases.append(String("[tool.mo-lsp]\nexcludePaths = [true]\n"))
    bad_elem_cases.append(
        String('[tool.mo-lsp]\nincludePaths = [["nested"]]\n')
    )
    for i in range(len(bad_elem_cases)):
        var st_be = LspRuntimeSettings()
        var err_be = st_be.apply_from_toml(bad_elem_cases[i])
        assert_true(Bool(err_be), bad_elem_cases[i])
        assert_true(
            "expected string element in array" in err_be.value(),
            err_be.value(),
        )

    # Reject mismatched TOML 1.1 kinds for known keys and non-table [tool.mo-lsp].
    var st_flt = LspRuntimeSettings()
    var err_flt = st_flt.apply_from_toml(
        String("[tool.mo-lsp]\nmaxWorkspaceFiles = 1.5\n")
    )
    assert_true(Bool(err_flt))
    assert_true(
        "expected integer" in err_flt.value() and "got float" in err_flt.value(),
        err_flt.value(),
    )

    var st_tbl = LspRuntimeSettings()
    var err_tbl = st_tbl.apply_from_toml(
        String("[tool.mo-lsp]\nmojoPath = { a = 1 }\n")
    )
    assert_true(Bool(err_tbl))
    assert_true(
        "expected string" in err_tbl.value() and "got table" in err_tbl.value(),
        err_tbl.value(),
    )

    var st_arr = LspRuntimeSettings()
    var err_arr = st_arr.apply_from_toml(
        String("[tool.mo-lsp.inlayHints]\nenabled = []\n")
    )
    assert_true(Bool(err_arr))
    assert_true(
        "expected boolean" in err_arr.value() and "got array" in err_arr.value(),
        err_arr.value(),
    )

    var not_tbl_toml = String('[tool]\nmo-lsp = "oops"\n')
    assert_true(has_tool_mo_lsp_section(not_tbl_toml))
    var st_nt = LspRuntimeSettings()
    var err_nt = st_nt.apply_from_toml(not_tbl_toml)
    assert_true(Bool(err_nt))
    assert_true("must be a table" in err_nt.value(), err_nt.value())

    # Malformed `[tool.mo-lsp]` files still match has_tool_mo_lsp_section and surface errors.
    var bad_headers = List[String]()
    bad_headers.append(String("[tool.mo-lsp]\nincludePaths = [unclosed\n"))
    bad_headers.append(String("[tool.mo-lsp]\nbad = ==\n"))
    bad_headers.append(String('[tool."mo-lsp"]\nbad = ==\n'))
    bad_headers.append(String("[tool.'mo-lsp']\nbad = ==\n"))
    bad_headers.append(String("[[tool.mo-lsp]]\nbad = ==\n"))
    bad_headers.append(String("[tool.mo-lsp\n"))
    for i in range(len(bad_headers)):
        assert_true(
            has_tool_mo_lsp_section(bad_headers[i]),
            String("expected header match for case ", i),
        )
        var st_bh = LspRuntimeSettings()
        assert_true(
            Bool(st_bh.apply_from_toml(bad_headers[i])),
            String("expected parse error for case ", i),
        )

    # Fallback scan must ignore comments, similarly-prefixed names, and triple-quoted strings.
    var non_matching_bad = List[String]()
    non_matching_bad.append(String("[tool.mo-lsp-other]\nbad = ==\n"))
    non_matching_bad.append(String("# [tool.mo-lsp]\nbad = ==\n"))
    non_matching_bad.append(
        String(
            "[project]\n"
            'description = """\n'
            "[tool.mo-lsp]\n"
            '"""\n'
            "bad = ==\n"
        )
    )
    non_matching_bad.append(
        String(
            "[project]\n"
            "note = '''\n"
            "[tool.mo-lsp]\n"
            "\\'''\n"
            "bad = ==\n"
        )
    )
    for i in range(len(non_matching_bad)):
        assert_false(
            has_tool_mo_lsp_section(non_matching_bad[i]),
            String("expected no header match for case ", i),
        )

    # Loader surfaces parse error for malformed `[tool.mo-lsp]` instead of skipping.
    var tmp = _make_temp_dir("toml11_badcfg")
    try:
        _write_file(
            join(tmp, "pixi.toml"),
            String("[tool.mo-lsp]\nincludePaths = [unclosed\n"),
        )
        var loaded = load_workspace_config_file_with_error(tmp)
        assert_false(Bool(loaded[0]))
        assert_true(loaded[1].endswith("pixi.toml"), loaded[1])
        assert_true("invalid TOML" in loaded[2], loaded[2])
    finally:
        _rm_rf(tmp)


def test_toml_subtable_types_and_fallback_headers() raises:
    # Known top-level subtable keys must require KindTag.Table (not string/array/bool/int).
    var subtable_keys = List[String]()
    subtable_keys.append(String("inlayHints"))
    subtable_keys.append(String("inlay_hints"))
    subtable_keys.append(String("completion"))
    subtable_keys.append(String("diagnostics"))
    subtable_keys.append(String("formatting"))
    subtable_keys.append(String("codeLens"))
    subtable_keys.append(String("code_lens"))
    var bad_vals = List[String]()
    bad_vals.append(String('"wrong"'))
    bad_vals.append(String("[]"))
    bad_vals.append(String("[1]"))
    bad_vals.append(String("true"))
    bad_vals.append(String("123"))
    for i in range(len(subtable_keys)):
        for j in range(len(bad_vals)):
            var doc = String(
                "[tool.mo-lsp]\n", subtable_keys[i], " = ", bad_vals[j], "\n"
            )
            var st = LspRuntimeSettings()
            var err = st.apply_from_toml(doc)
            assert_true(
                Bool(err),
                String(
                    "expected error for ",
                    subtable_keys[i],
                    " = ",
                    bad_vals[j],
                ),
            )
            assert_true("expected table" in err.value(), err.value())

    # NUL byte inside a known subtable key assigned a string still reports NUL error.
    var st_sub_nul = LspRuntimeSettings()
    var err_sub_nul = st_sub_nul.apply_from_toml(
        String('[tool.mo-lsp]\ninlayHints = "a\\u0000b"\n')
    )
    assert_true(Bool(err_sub_nul))
    assert_true("NUL" in err_sub_nul.value(), err_sub_nul.value())

    # Valid-named unknown subtable holding a NUL string value is rejected.
    var st_unk_nul = LspRuntimeSettings()
    var err_unk_nul = st_unk_nul.apply_from_toml(
        String('[tool.mo-lsp.unknown]\nx = "a\\u0000b"\n')
    )
    assert_true(Bool(err_unk_nul))
    assert_true("NUL" in err_unk_nul.value(), err_unk_nul.value())

    # UTF-8 BOM + escaped/dotted/unclosed/trailing-garbage malformed headers.
    var bom_bytes = List[UInt8]()
    bom_bytes.append(UInt8(0xEF))
    bom_bytes.append(UInt8(0xBB))
    bom_bytes.append(UInt8(0xBF))
    var bom = String(StringSpan(unsafe_from_utf8=bom_bytes))

    var bom_valid = String(bom, "[tool.mo-lsp]\nmaxWorkspaceFiles = 5\n")
    assert_true(has_tool_mo_lsp_section(bom_valid))
    var st_bom_v = LspRuntimeSettings()
    var err_bom_v = st_bom_v.apply_from_toml(bom_valid)
    assert_true(Bool(err_bom_v))
    assert_true("line 1:" in err_bom_v.value(), err_bom_v.value())

    var malformed_cases = List[String]()
    malformed_cases.append(String('["\\u0074ool"."mo-lsp"]\nbad = ==\n'))
    malformed_cases.append(String('[tool."mo\\u002dlsp"]\nbad = ==\n'))
    malformed_cases.append(String('[tool."\\x6do-lsp"]\nbad = ==\n'))
    malformed_cases.append(String('[tool."mo\\U0000002dlsp"]\nbad = ==\n'))
    malformed_cases.append(String('[[tool."mo\\u002dlsp"]]\nbad = ==\n'))
    malformed_cases.append(String(bom, "[tool.mo-lsp]\nbad = ==\n"))
    malformed_cases.append(String("tool.mo-lsp.includePaths = [unclosed\n"))
    malformed_cases.append(String("tool.mo-lsp.bad = ==\n"))
    malformed_cases.append(String('["\\u0074ool"]."mo-lsp".x = [\n'))
    malformed_cases.append(String('"\\u0074ool"."mo-lsp".x = [\n'))
    malformed_cases.append(String('[tool."mo-lsp]\nbad = ==\n'))
    malformed_cases.append(String("[tool.mo-lsp garbage\n"))
    for i in range(len(malformed_cases)):
        assert_true(
            has_tool_mo_lsp_section(malformed_cases[i]),
            String("expected header match for malformed case ", i),
        )
        var st_mc = LspRuntimeSettings()
        assert_true(
            Bool(st_mc.apply_from_toml(malformed_cases[i])),
            String("expected parse error for malformed case ", i),
        )

    # Loader surfaces parse errors for BOM, escaped, dotted, unclosed, and trailing-garbage files.
    var tmp = _make_temp_dir("toml11_fb_hdr")
    try:
        var loader_cases = List[String]()
        loader_cases.append(bom_valid.copy())
        loader_cases.append(String('["\\u0074ool"."mo-lsp"]\nbad = ==\n'))
        loader_cases.append(String("tool.mo-lsp.includePaths = [unclosed\n"))
        loader_cases.append(String('[tool."mo-lsp]\nbad = ==\n'))
        loader_cases.append(String("[tool.mo-lsp garbage\n"))
        for i in range(len(loader_cases)):
            var ws = join(tmp, String("ws_", i))
            makedirs(ws, exist_ok=True)
            _write_file(join(ws, "pixi.toml"), loader_cases[i])
            var loaded = load_workspace_config_file_with_error(ws)
            assert_false(Bool(loaded[0]), String("loader case ", i))
            assert_true(loaded[1].endswith("pixi.toml"), loaded[1])
            assert_true("invalid TOML" in loaded[2], loaded[2])
    finally:
        _rm_rf(tmp)

    # Negative controls must remain False.
    var neg_cases = List[String]()
    neg_cases.append(String("[tool.mo-lsp-other]\nbad = ==\n"))
    neg_cases.append(String("[tool.mo-lsp_extra]\nbad = ==\n"))
    neg_cases.append(String("[other.tool.mo-lsp]\nbad = ==\n"))
    neg_cases.append(String("[tool.mo-lsp-v2]\nx = [\n"))
    neg_cases.append(String("# [tool.mo-lsp]\nbad = ==\n"))
    neg_cases.append(
        String(
            "[project]\n"
            'description = """\n'
            "[tool.mo-lsp]\n"
            '"""\n'
            "bad = ==\n"
        )
    )
    neg_cases.append(
        String(
            "[project]\n"
            "note = '''\n"
            "[tool.mo-lsp]\n"
            "\\'''\n"
            "bad = ==\n"
        )
    )
    neg_cases.append(
        String(
            "[project]\n"
            "note = '''\n"
            '[tool."mo\\u002dlsp"]\n'
            "'''\n"
            "bad = ==\n"
        )
    )
    neg_cases.append(String("[tool.'mo\\u002dlsp']\nbad = ==\n"))
    neg_cases.append(String('[tool."mo-lsp other"]\nbad = ==\n'))
    neg_cases.append(String("other = '[tool.mo-lsp]'\nbad = ==\n"))
    neg_cases.append(String('[other]\n"tool.mo-lsp.bad" = [\n'))
    neg_cases.append(String("[other]\ntool.mo-lsp.bad = [\n"))
    neg_cases.append(String(bom, "# [tool.mo-lsp]\nbad = ==\n"))
    for i in range(len(neg_cases)):
        assert_false(
            has_tool_mo_lsp_section(neg_cases[i]),
            String("expected False for negative case ", i),
        )


def test_doctor_report_serde_schema() raises:
    var empty_rep = _DoctorReport(
        cache_error=String(""),
        capability_profile=String("auto-modern"),
        config_error=String(""),
        config_file=None,
        healthy=False,
        include_roots=List[String](),
        moimg_cache_path=None,
        moimg_cache_state=String("unavailable"),
        moimg_mmap_us=UInt64(0),
        mojo_path=None,
        std_mojoc=None,
        version=String("0.4.0"),
        workspace=String("/ws"),
    )
    assert_equal(
        to_json(empty_rep),
        String(
            '{"capabilityProfile":"auto-modern","configFile":null,'
            '"healthy":false,"includeRoots":[],"moimgCachePath":null,'
            '"moimgCacheState":"unavailable","moimgMmapUs":0,'
            '"mojoPath":null,"stdMojoc":null,"version":"0.4.0",'
            '"workspace":"/ws"}'
        ),
    )

    var roots = List[String]()
    roots.append(String("src"))
    roots.append(String("lib"))
    var full_rep = _DoctorReport(
        cache_error=String("bad cache"),
        capability_profile=String("extended"),
        config_error=String("bad cfg"),
        config_file=Optional(String("/ws/mo-lsp.json")),
        healthy=True,
        include_roots=roots^,
        moimg_cache_path=Optional(String("/cache/base.moimg")),
        moimg_cache_state=String("hit"),
        moimg_mmap_us=UInt64(42),
        mojo_path=Optional(String("/bin/mojo")),
        std_mojoc=Optional(String("/lib/std.mojoc")),
        version=String("0.4.0"),
        workspace=String("/ws"),
    )
    assert_equal(
        to_json(full_rep),
        String(
            '{"cacheError":"bad cache","capabilityProfile":"extended",'
            '"configError":"bad cfg","configFile":"/ws/mo-lsp.json",'
            '"healthy":true,"includeRoots":["src","lib"],'
            '"moimgCachePath":"/cache/base.moimg","moimgCacheState":"hit",'
            '"moimgMmapUs":42,"mojoPath":"/bin/mojo",'
            '"stdMojoc":"/lib/std.mojoc","version":"0.4.0",'
            '"workspace":"/ws"}'
        ),
    )


def main() raises:
    var args = argv()
    var filt = String("")
    if len(args) > 1:
        filt = String(args[1])
    var runner = TestRunner("lsp_config", filt)
    runner.run(
        "settings_json_parsing_and_wrappers",
        test_settings_json_parsing_and_wrappers,
    )
    runner.run(
        "settings_toml_parsing_and_errors",
        test_settings_toml_parsing_and_errors,
    )
    runner.run("settings_precedence_merge", test_settings_precedence_merge)
    runner.run(
        "workspace_config_file_loader_priority",
        test_workspace_config_file_loader_priority,
    )
    runner.run(
        "discovery_roots_std_mojoc_and_mojo_cli",
        test_discovery_roots_std_mojoc_and_mojo_cli,
    )
    runner.run(
        "run_doctor_outputs_and_exit_codes",
        test_run_doctor_outputs_and_exit_codes,
    )
    runner.run(
        "doctor_report_serde_schema",
        test_doctor_report_serde_schema,
    )
    runner.run(
        "scheduler_priorities_and_cancel_all",
        test_scheduler_priorities_and_cancel_all,
    )
    runner.run(
        "module_loader_project_first_truncation",
        test_module_loader_project_first_truncation,
    )
    runner.run(
        "atomic_write_unique_concurrency",
        test_atomic_write_unique_concurrency,
    )
    runner.run("toml_regressions", test_toml_regressions)
    runner.run("toml_1_1_motoml_features", test_toml_1_1_motoml_features)
    runner.run(
        "toml_subtable_types_and_fallback_headers",
        test_toml_subtable_types_and_fallback_headers,
    )
    runner.run(
        "json_array_settings_wrap_and_exclusions",
        test_json_array_settings_wrap_and_exclusions,
    )
    runner.run(
        "module_loader_symlink_tp_deferred",
        test_module_loader_symlink_tp_deferred,
    )
    runner.run(
        "m1_3_config_and_loader_regressions",
        test_m1_3_config_and_loader_regressions,
    )
    runner.run("m1_4_config_regressions", test_m1_4_config_regressions)
    runner.run(
        "m1_5_utf8_normpath_and_dslash_root",
        test_m1_5_utf8_normpath_and_dslash_root,
    )
    runner.run(
        "multi_root_folder_config_and_utf8_and_path_fallback",
        test_multi_root_folder_config_and_utf8_and_path_fallback,
    )
    runner.finish()


def test_multi_root_folder_config_and_utf8_and_path_fallback() raises:
    var tmp = _make_temp_dir("post_adopt_cfg")
    var orig_cwd = String(os_cwd())
    var orig_path = posix_getenv("PATH")
    var orig_conda = posix_getenv("CONDA_PREFIX")
    try:
        # 1. Multi-root merge_workspace_folder_config unions resolved includePaths/excludePaths
        #    while preserving merge_settings_precedence override semantics.
        var ws_a = join(tmp, "ws_a")
        var ws_b = join(tmp, "ws_b")
        var vend_a = join(ws_a, "vendor_a")
        var vend_b = join(ws_b, "vendor_b")
        makedirs(vend_a, exist_ok=True)
        makedirs(vend_b, exist_ok=True)

        var st_a = LspRuntimeSettings()
        var da = _unwrap_ok_eager(
            parse_lsp_json_eager(
                String(
                    '{"includePaths":["vendor_a"],"excludePaths":["gen_a"]}'
                )
            )
        )
        st_a.apply_from_json(da.root())

        var st_b = LspRuntimeSettings()
        var db = _unwrap_ok_eager(
            parse_lsp_json_eager(
                String(
                    '{"includePaths":["vendor_b"],"excludePaths":["gen_b"]}'
                )
            )
        )
        st_b.apply_from_json(db.root())

        var st_empty = LspRuntimeSettings()
        var de = _unwrap_ok_eager(parse_lsp_json_eager(String('{"includePaths":[]}')))
        st_empty.apply_from_json(de.root())

        var merged = LspRuntimeSettings()
        merged.merge_workspace_folder_config(st_a, ws_a)
        merged.merge_workspace_folder_config(st_b, ws_b)
        merged.merge_workspace_folder_config(st_empty, ws_b)
        assert_equal(len(merged.include_paths), 2)
        assert_true(vend_a in merged.include_paths)
        assert_true(vend_b in merged.include_paths)
        assert_equal(len(merged.exclude_paths), 2)
        assert_true(String("gen_a") in merged.exclude_paths)
        assert_true(String("gen_b") in merged.exclude_paths)

        # didChangeConfiguration still overrides config_file via merge_settings_precedence.
        var override_cfg = LspRuntimeSettings()
        var dov = _unwrap_ok_eager(
            parse_lsp_json_eager(String('{"includePaths":["/override_only"]}'))
        )
        override_cfg.apply_from_json(dov.root())
        var final_st = merge_settings_precedence(
            LspRuntimeSettings(),
            merged,
            LspRuntimeSettings(),
            override_cfg,
            LspRuntimeSettings(),
        )
        assert_equal(len(final_st.include_paths), 1)
        assert_equal(final_st.include_paths[0], String("/override_only"))

        # 2. Invalid UTF-8 bytes in pixi.toml and mo-lsp.json surface in loader & --doctor.
        var bad_utf8_toml = List[UInt8]()
        var toml_prefix = String('[tool.mo-lsp]\nincludePaths = ["')
        var toml_suffix = String('"]\n')
        for b in toml_prefix.as_bytes():
            bad_utf8_toml.append(b)
        bad_utf8_toml.append(UInt8(0xFF))
        bad_utf8_toml.append(UInt8(0xFE))
        for b in toml_suffix.as_bytes():
            bad_utf8_toml.append(b)

        var bad_toml_ws = join(tmp, "bad_utf8_toml_ws")
        makedirs(bad_toml_ws, exist_ok=True)
        _write_bytes_file(join(bad_toml_ws, "pixi.toml"), bad_utf8_toml)
        var t_res = load_workspace_config_file_with_error(bad_toml_ws)
        assert_false(Bool(t_res[0]))
        assert_true(t_res[1].endswith("pixi.toml"), t_res[1])
        assert_true("failed to read" in t_res[2], t_res[2])
        var t_doc = run_doctor(workspace_dir=bad_toml_ws, json_output=True)
        assert_equal(t_doc[0], 1, t_doc[1])
        assert_true('"healthy":false' in t_doc[1], t_doc[1])
        var t_jdoc = _unwrap_ok_eager(parse_lsp_json_eager(t_doc[1]), t_doc[1])
        assert_false(json_get_bool(t_jdoc.root(), "healthy").value())
        assert_true(
            json_get_str(t_jdoc.root(), "configError").value().byte_length() > 0
        )

        var bad_utf8_json = List[UInt8]()
        var json_prefix = String('{"mojoPath":"')
        var json_suffix = String('"}')
        for b in json_prefix.as_bytes():
            bad_utf8_json.append(b)
        bad_utf8_json.append(UInt8(0xFF))
        bad_utf8_json.append(UInt8(0xFE))
        for b in json_suffix.as_bytes():
            bad_utf8_json.append(b)

        var bad_json_ws = join(tmp, "bad_utf8_json_ws")
        makedirs(bad_json_ws, exist_ok=True)
        _write_bytes_file(join(bad_json_ws, "mo-lsp.json"), bad_utf8_json)
        var j_res = load_workspace_config_file_with_error(bad_json_ws)
        assert_false(Bool(j_res[0]))
        assert_true(j_res[1].endswith("mo-lsp.json"), j_res[1])
        assert_true("failed to read" in j_res[2], j_res[2])
        var j_doc = run_doctor(workspace_dir=bad_json_ws, json_output=True)
        assert_equal(j_doc[0], 1, j_doc[1])
        var j_jdoc = _unwrap_ok_eager(parse_lsp_json_eager(j_doc[1]), j_doc[1])
        assert_false(json_get_bool(j_jdoc.root(), "healthy").value())
        assert_true(
            json_get_str(j_jdoc.root(), "configError").value().byte_length() > 0
        )

        # 3. find_default_std_mojoc_path() falls back to PATH `mojo` -> ../lib/mojo/std.mojoc,
        #    skipping shims that lack a sibling std.mojoc.
        var empty_cwd = join(tmp, "empty_cwd")
        var shim_dir = join(tmp, "shim_bin")
        var real_env_bin = join(tmp, "real_env", "bin")
        var real_env_std_dir = join(tmp, "real_env", "lib", "mojo")
        var real_env_std = join(real_env_std_dir, "std.mojoc")
        makedirs(empty_cwd, exist_ok=True)
        makedirs(shim_dir, exist_ok=True)
        makedirs(real_env_bin, exist_ok=True)
        makedirs(real_env_std_dir, exist_ok=True)
        var shim_mojo = join(shim_dir, "mojo")
        var real_mojo = join(real_env_bin, "mojo")
        _write_file(shim_mojo, String("#!/bin/sh\n"))
        _chmod_exec(shim_mojo)
        _write_file(real_mojo, String("#!/bin/sh\n"))
        _chmod_exec(real_mojo)
        _write_file(real_env_std, String("fake-std"))

        assert_equal(_chdir(empty_cwd), 0)
        _ = _unsetenv("CONDA_PREFIX")
        assert_equal(
            _setenv("PATH", String(shim_dir, ":", real_env_bin)), 0
        )
        var found_opt = find_default_std_mojoc_path()
        assert_true(Bool(found_opt), "expected PATH mojo std.mojoc fallback")
        assert_equal(
            _safe_normpath(found_opt.value()),
            _safe_normpath(real_env_std),
        )
    finally:
        _ = _chdir(orig_cwd)
        _ = _setenv("PATH", orig_path)
        if orig_conda.byte_length() > 0:
            _ = _setenv("CONDA_PREFIX", orig_conda)
        else:
            _ = _unsetenv("CONDA_PREFIX")
        _rm_rf(tmp)
